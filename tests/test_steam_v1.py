import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import mujoco
import numpy as np
import torch
from transformers import AutoProcessor, GenerationConfig, Qwen2VLConfig, Qwen2VLForConditionalGeneration

from crossha.backbone import FrozenPolicy
from crossha.v1.assets import native_archive_path
from crossha.v1.contracts import FIELD_NAMES, HORIZON, STEAM_SEQUENCE, compile_call
from crossha.v1.native import Proposal, native_labels, raw_action_order
from crossha.v1.network import Prefix, SKILL_NAMES, append_text_tokens, reference_trajectory
from crossha.v1.runtime import Policy, checkpoint_has_trained_repair, placement_near_receptacle
from crossha.v1.steam_capnet import point_loss
from crossha.v1.steam_eval import pose_path
from crossha.v1.steam_prepare import demonstrated_tcp_reference
from crossha.v1.steam_rollout import SteamOverrides
from crossha.v1.steam_verify import wilson
from crossha.v1.train import loss_for


class SteamTests(unittest.TestCase):
    def test_native_archive_asset_layout(self):
        self.assertEqual(native_archive_path("objects/lightwheel","lightwheel/stool/Stool003/model.xml"),
                         Path("objects/lightwheel/stool/Stool003/model.xml"))
        self.assertEqual(native_archive_path("fixtures","fixtures/windows/Window002/model.xml"),
                         Path("fixtures/windows/Window002/model.xml"))
        self.assertIsNone(native_archive_path("objects/lightwheel","README.md"))
        with self.assertRaises(ValueError):
            native_archive_path("fixtures","fixtures/../../another.xml")

    def test_reference_and_action_layout(self):
        self.assertEqual(STEAM_SEQUENCE, ("place_in_microwave", "place_in_microwave", "close_door", "press_start"))
        np.testing.assert_array_equal(raw_action_order(np.arange(12)), [5,6,7,8,9,10,11,0,1,2,3,4])
        steps=list(pose_path((np.zeros(3),np.eye(3)),(np.array([.10,0.,0.]),np.eye(3))))
        self.assertEqual(len(steps),16)
        np.testing.assert_allclose(steps[-1][0],[.10,0.,0.])

    def test_measured_tcp_reference_accounts_for_base_motion(self):
        proprio = np.zeros((3,16), dtype=np.float32)
        proprio[:,6] = proprio[:,13] = 1.
        proprio[:,7] = .2
        proprio[1:,0] = .1
        proprio[1:,5:7] = np.sqrt(.5)
        action = np.zeros((3,12), dtype=np.float32)
        action[1,11] = 1.
        reference = demonstrated_tcp_reference(SimpleNamespace(proprio=proprio, action=action),0,3)
        np.testing.assert_allclose(reference[:,:3], [[.1,.2,0.]]*3, atol=1e-6)
        np.testing.assert_allclose(reference[:,3:6], [[-.1,.2,0.]]*3, atol=1e-6)
        np.testing.assert_allclose(reference[:,6:9], [[0.,0.,np.pi/2]]*3, atol=1e-6)
        np.testing.assert_array_equal(reference[:,9], [-1.,1.,-1.])

    def test_start_button_axis_points_into_the_rotated_panel(self):
        model = mujoco.MjModel.from_xml_string("""
            <mujoco><worldbody><body name="oven" quat="0.70710678 0 0 0.70710678">
                <geom name="oven_start_button" type="box" pos="0.2 -0.1 0"
                      size="0.02 0.001 0.02"/>
            </body></worldbody></mujoco>
        """)
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        labels = native_labels("press_start", model, data, Proposal("button", "oven"), None)
        np.testing.assert_allclose(labels["contact"], [.1,.2,0.], atol=1e-6)
        np.testing.assert_allclose(labels["axis"], [-1.,0.,0.], atol=1e-6)

    def test_reference_progresses_toward_distant_placement_in_bounded_chunks(self):
        history = torch.zeros(1, 8, 16)
        history[0, -1, 14:16] = .04
        pose = torch.eye(4)[None, None].repeat(1, 2, 1, 1)
        labels = {"contact":(torch.tensor([[.5,0.,0.]]),None),
                  "goal_point":(torch.tensor([[.8,0.,0.]]),None)}
        block, _ = reference_trajectory("place_in_microwave", torch.zeros(1), labels, pose,
                                        torch.tensor([[0,0,1]]), history)
        torch.testing.assert_close(block[0, -1, 3:6].norm(), torch.tensor(.09))
        self.assertGreater(float(block[0, -1, 0]), 0.)

    def test_grasped_item_lifts_with_an_aperture_above_the_empty_gripper_threshold(self):
        history = torch.zeros(1, 8, 16)
        history[0, -1, 7:10] = torch.tensor([.4,0.,.1])
        history[0, -1, 14:16] = .03
        pose = torch.eye(4)[None, None].repeat(1, 2, 1, 1)
        pose[0, 0, :3, 3] = torch.tensor([.4,0.,.08])
        fields = {"contact":(torch.tensor([[0.,0.,.02]]),None),
                  "goal_point":(torch.tensor([[.5,.3,.15]]),None)}
        block, _ = reference_trajectory("place_in_microwave", torch.zeros(1), fields, pose,
                                        torch.tensor([[0,0,1]]), history,
                                        holding=torch.tensor([True]),lift_height=torch.tensor([.26]))
        torch.testing.assert_close(block[0, -1, :3], torch.tensor([.4,0.,.19]))
        self.assertEqual(float(block[0, -1, 9]), 1.)

    def test_rim_grasp_aligns_the_osc_jaw_axis_with_the_rim_normal(self):
        history = torch.zeros(1, 8, 16)
        history[0, -1, 7:10] = torch.tensor([.1, 0., .15])
        history[0, -1, 10:14] = torch.tensor([1., -1., 0., 0.]) / np.sqrt(2.)
        history[0, -1, 14:16] = torch.tensor([.04, -.04])
        pose = torch.eye(4)[None, None].repeat(1, 2, 1, 1)
        fields = {"contact": (torch.tensor([[.1, 0., .02]]), None),
                  "goal_point": (torch.tensor([[.5, .3, .15]]), None)}
        block, _ = reference_trajectory("place_in_microwave", torch.zeros(1), fields, pose,
                                        torch.tensor([[0, 0, 1]]), history)
        torch.testing.assert_close(block[0, -1, :3], torch.tensor([.1, 0., .06]))
        torch.testing.assert_close(block[0, -1, 6:9], torch.zeros(3), atol=1e-6, rtol=0.)

    def test_off_center_vegetable_contact_keeps_the_ordinary_grasp(self):
        history = torch.zeros(1, 8, 16)
        history[0, -1, 7:10] = torch.tensor([.1, 0., .1])
        history[0, -1, 13] = 1.
        history[0, -1, 14:16] = torch.tensor([.04, -.04])
        pose = torch.eye(4)[None, None].repeat(1, 2, 1, 1)
        fields = {"contact": (torch.tensor([[.1, 0., .02]]), None),
                  "goal_point": (torch.tensor([[.5, .3, .15]]), None)}
        block, _ = reference_trajectory("place_in_microwave", torch.zeros(1), fields, pose,
                                        torch.tensor([[0, 0, 1]]), history, rim_grasp=False)
        torch.testing.assert_close(block[0, -1, :3], torch.tensor([.1, 0., .02]))
        torch.testing.assert_close(block[0, -1, 6:9], torch.zeros(3))

    def test_bowl_placement_checks_the_catch_volume_below_the_release_point(self):
        bowl=SimpleNamespace(proposal="bowl:receptacle",
                             points=np.array([[-.07,-.07,.91],[.07,.07,.98],[-.07,.07,.98],[.07,-.07,.91]]))
        goal=np.array([0.,0.,1.07])
        vegetable=SimpleNamespace(points=np.array([[0.,0.,.95]]))
        self.assertTrue(placement_near_receptacle(vegetable,bowl,goal,.055))
        vegetable.points=np.array([[.10,0.,.95]])
        self.assertFalse(placement_near_receptacle(vegetable,bowl,goal,.055))

    def test_truth_fields_resolve_a_bound_distractor_to_its_native_object(self):
        world=SimpleNamespace(microwave=SimpleNamespace(name="oven"),
                              grasp_point=Mock(return_value=np.zeros(3)),
                              placement=Mock(return_value=(np.ones(3),None)))
        observation=SimpleNamespace(parts={
            "item":SimpleNamespace(proposal="distr_counter_1:object",world_from_part=np.eye(4)),
            "receiver":SimpleNamespace(proposal="oven:receptacle",world_from_part=np.eye(4)),
        })
        inv=compile_call("place_in_microwave",{"object":"item","receptacle":"receiver"},
                         {"item":"object","receiver":"receptacle"})
        SteamOverrides(world, ("fields",), "PA", align_enabled=False).fields(inv,observation,torch.as_tensor)
        world.grasp_point.assert_called_once_with("distr_counter_1")
        world.placement.assert_called_once_with("microwave",item="distr_counter_1")

    def test_actions_train_with_planned_and_paired_references(self):
        contact = torch.tensor([[.2,0.,0.]])
        axis = torch.tensor([[1.,0.,0.]])
        logvar = torch.zeros(1,1)
        fields = torch.zeros(1,len(FIELD_NAMES),3)
        fields[0,FIELD_NAMES.index("axis")] = axis[0]
        paired = torch.full((1,HORIZON,10), 2.)
        batch = dict(points=torch.zeros(1,1,128,3),poses=torch.eye(4)[None,None],
                     kinds=torch.zeros(1,1,dtype=torch.long),history=torch.zeros(1,8,16),
                     i4=torch.zeros(1,1,2),i4_mask=torch.zeros(1,1,dtype=torch.bool),
                     bindings=torch.zeros(1,3,dtype=torch.long),targets=torch.tensor([[.016,.015]]),
                     fields=fields,reference=paired,reference_known=torch.tensor([True]),
                     scripted_osc=torch.tensor([True]),action=torch.zeros(1,HORIZON,12),
                     action_mask=torch.ones(1,HORIZON,dtype=torch.bool))
        model = SimpleNamespace(training=True,encode_geometry=Mock(return_value=(torch.zeros(1,1,2),torch.zeros(1,2))),
                                fields=Mock(return_value={"contact":(contact,logvar),"axis":(axis,logvar)}),
                                actions=Mock(return_value=torch.zeros(1,HORIZON,12)))
        self.assertTrue(torch.isfinite(loss_for(model,"actions",batch,"press_start","robocasa_normalized")))
        references = [call.args[0] for call in model.actions.call_args_list]
        self.assertEqual(len(references),2)
        self.assertFalse(torch.equal(references[0],paired))
        torch.testing.assert_close(references[1],paired)
        model.training = False
        model.actions.reset_mock()
        loss_for(model,"actions",batch,"press_start","robocasa_normalized")
        model.actions.assert_called_once()
        self.assertFalse(torch.equal(model.actions.call_args.args[0],paired))

    def test_capnet_losses_reach_every_head(self):
        output=[torch.zeros((30,n),requires_grad=True) for n in (3,960,10)]
        truth=torch.arange(30)%10
        offsets=torch.full((30,3),.02)
        bins=torch.zeros(30,3,dtype=torch.long)
        point_loss(output,truth,offsets,bins).backward()
        self.assertTrue(all(t.grad is not None and t.grad.abs().max()>0 for t in output))

    def test_policy_selects_compatible_roles_jointly(self):
        network = torch.nn.Linear(1, 1)
        logits = torch.zeros((1, len(SKILL_NAMES)))
        logits[0, SKILL_NAMES.index("place_in_microwave")] = 10.
        logits[0, SKILL_NAMES.index("close_door")] = 5.
        backbone = SimpleNamespace(encode=Mock(return_value=SimpleNamespace(summary=torch.zeros(1))))
        policy = Policy(backbone, network, None, "robocasa_normalized")
        allowed = ("place_in_microwave", "close_door")
        bowl = SimpleNamespace(kind="object", proposal="bowl")
        container = SimpleNamespace(kind="receptacle", proposal="bowl:receptacle")
        vegetable = SimpleNamespace(kind="object", proposal="vegetable")
        door = SimpleNamespace(kind="door", proposal="microwave:door")

        def snapshot(parts):
            count = len(parts)
            return SimpleNamespace(
                parts=parts, images=(), summary="", proprio=np.zeros((8,16)),
                geometry=lambda: (np.zeros((count,1,3)), np.zeros((count,4,4)), np.zeros(count)),
            )

        scores = torch.zeros((1,3,4))
        scores[0,1,:2] = torch.tensor([10.,3.])
        network.select = Mock(return_value=(logits,scores))
        scene = snapshot({"bowl":bowl,"vegetable":vegetable,"receiver":container,"door":door})
        call = policy.decide("SteamInMicrowave",scene,(),allowed)
        self.assertEqual(call.skill,"place_in_microwave")
        self.assertEqual(call.bindings,{"object":"vegetable","receptacle":"receiver"})

        constrained = Policy(backbone, network, None, "robocasa_normalized", exclude_completed_bindings=True)
        progress = [{"skill":"place_in_microwave", "status":"completed",
                     "bindings":{"object":"vegetable", "receptacle":"bowl:receptacle"}}]
        call = constrained.decide("SteamInMicrowave",scene,progress,allowed)
        self.assertEqual(call.skill,"close_door")

        network.select.return_value = (logits,torch.zeros((1,3,3)))
        unavailable = snapshot({"bowl":bowl,"receiver":container,"door":door})
        call = policy.decide("SteamInMicrowave",unavailable,(),allowed)
        self.assertEqual(call.skill,"close_door")
        self.assertEqual(call.bindings,{"part":"door"})

    def test_checkpoint_enables_repair_only_after_training(self):
        checkpoint = {"model": {"repair.0.weight": torch.ones(2, 3)}}
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "policy.pt"
            self.assertFalse(checkpoint_has_trained_repair(checkpoint, path))
            torch.save({"model": checkpoint["model"], "history": [{"epoch": 1}]}, path.with_name("repair.pt"))
            self.assertTrue(checkpoint_has_trained_repair(checkpoint, path))
            unmatched = {"model": {"repair.0.weight": torch.zeros(2, 3)}}
            self.assertFalse(checkpoint_has_trained_repair(unmatched, path))
            self.assertFalse(checkpoint_has_trained_repair(dict(checkpoint, trained_stages=["fields"]), path))
            self.assertTrue(checkpoint_has_trained_repair(dict(unmatched, trained_stages=["repair"]), path))

    def test_next_invocation_conditions_on_completed_semantic_bindings(self):
        parts = {
            "part-1": SimpleNamespace(kind="object", proposal="vegetable"),
            "part-2": SimpleNamespace(kind="receptacle", proposal="bowl:receptacle"),
            "part-3": SimpleNamespace(kind="door", proposal="microwave:door"),
        }
        kinds = {uid: part.kind for uid, part in parts.items()}
        first = compile_call("place_in_microwave", {"object": "part-1", "receptacle": "part-2"}, kinds)
        next_call = compile_call("close_door", {"part": "part-3"}, kinds)
        scene = SimpleNamespace(parts=parts, images=(), summary="", tick=1, events={
            "place_in_microwave:vegetable:bowl:receptacle", "close_door:microwave:door",
        })
        backbone = SimpleNamespace(encode=Mock(return_value=SimpleNamespace(tokens=torch.zeros(1,1))))
        perception = SimpleNamespace(reset=Mock(),update=Mock(return_value=scene))
        backend = SimpleNamespace(observe=Mock(),success=False,action_space="robocasa_normalized",task="SteamInMicrowave")
        policy = Policy(backbone,torch.nn.Linear(1,1),perception,backend.action_space)
        seen=[]

        def decide(task,snapshot,progress,allowed,**options):
            seen.append(list(progress))
            return (first,next_call)[len(seen)-1]

        policy.decide=decide
        report=policy.run(backend,"SteamInMicrowave",max_invocations=2)
        self.assertEqual(seen,[[],[dict(skill="place_in_microwave",bindings={
            "object":"vegetable","receptacle":"bowl:receptacle",
        },status="completed")]])
        self.assertEqual(report["progress"][0]["invocation"]["bindings"],first.bindings)

    def test_backend_success_completes_without_a_perception_event(self):
        action_space="robocasa_normalized"
        snapshot=SimpleNamespace(parts={"button":SimpleNamespace(proposal="microwave:button")},
                                 images=(),summary="",tick=1,events=set())
        backbone=SimpleNamespace(encode=Mock(return_value=SimpleNamespace(tokens=torch.zeros(1,1))))
        perception=SimpleNamespace(reset=Mock(),update=Mock(return_value=snapshot))
        backend=SimpleNamespace(observe=Mock(),success=True,action_space=action_space,execute=Mock())
        policy=Policy(backbone,torch.nn.Linear(1,1),perception,action_space)
        policy.decide=Mock(return_value=compile_call("press_start",{"part":"button"},{"button":"button"}))
        report=policy.run(backend,"SteamInMicrowave")
        self.assertEqual(report["status"],"completed")
        self.assertEqual(report["progress"][-1]["reason"],"task_success")
        backend.execute.assert_not_called()

    def test_openha_decoder_config_loads_with_pinned_transformers(self):
        raw_config = Qwen2VLConfig(hidden_size=64, eos_token_id=19).to_dict()
        raw_config["text_config"] = {"hidden_size": 64, "eos_token_id": 19}
        with tempfile.TemporaryDirectory() as folder:
            (Path(folder) / "config.json").write_text(json.dumps(raw_config))
            with patch.object(AutoProcessor, "from_pretrained"):
                with patch.object(Qwen2VLForConditionalGeneration, "from_pretrained") as load:
                    FrozenPolicy.load(folder, "")
            config = load.call_args.kwargs["config"]
        self.assertEqual(config.hidden_size, 64)
        self.assertEqual(GenerationConfig.from_model_config(config).eos_token_id, 19)

    def test_multimodal_prefix_matches_uncached_hidden_state(self):
        cfg=Qwen2VLConfig(vocab_size=128,hidden_size=48,intermediate_size=64,num_hidden_layers=3,
                          num_attention_heads=3,num_key_value_heads=1,image_token_id=100,video_token_id=101,
                          vision_start_token_id=102,vision_end_token_id=103,
                          rope_scaling={"rope_type":"default","mrope_section":[2,3,3]},
                          vision_config={"depth":1,"embed_dim":32,"hidden_size":48,"num_heads":4,
                                         "patch_size":2,"temporal_patch_size":2,"spatial_merge_size":2})
        model=Qwen2VLForConditionalGeneration(cfg).eval()
        ids=torch.tensor([[4,102,100,100,100,100,103,7,8,9,10]])
        mask=torch.ones_like(ids)
        grid=torch.tensor([[1,4,4]])
        pixels=torch.rand(16,24)
        size=8
        with torch.inference_mode():
            positions,deltas=model.get_rope_index(ids[:,:size],grid,None,mask[:,:size])
            original=model(input_ids=ids[:,:size],attention_mask=mask[:,:size],pixel_values=pixels,
                           image_grid_thw=grid,position_ids=positions,use_cache=True,output_hidden_states=True)
            hidden=original.hidden_states[-2][0]
            prefix=Prefix(hidden,hidden.mean(0),ids[:,:size],original.past_key_values,int(positions.max()),deltas)
            cached=append_text_tokens(model,prefix,ids,mask)
            full=model(input_ids=ids,attention_mask=mask,pixel_values=pixels,image_grid_thw=grid,
                       use_cache=False,output_hidden_states=True)
        torch.testing.assert_close(cached.tokens,full.hidden_states[-2][0],atol=1e-3,rtol=0)

    def test_confidence_interval_for_no_success(self):
        low,high=wilson(0,50)
        self.assertLessEqual(low,1e-12)
        self.assertGreater(high,0.)


if __name__=="__main__":
    unittest.main()
