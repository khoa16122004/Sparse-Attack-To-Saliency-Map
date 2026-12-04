import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch
from torchvision.models.vision_transformer import VisionTransformer

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "core"))

import explain_method
from util import get_explainable_method, get_torchvision_model


class ExplainableMethodTests(unittest.TestCase):
    def test_supported_methods_resolve_to_existing_implementations(self):
        methods = {
            "simple_gradient": explain_method.simple_gradient_map,
            "integrated_gradients": explain_method.integrated_gradients,
            "input_gradient": explain_method.input_gradient_map,
            "grad_cam": explain_method.grad_cam,
            "raw_attention": explain_method.raw_attention,
            "attention_rollout": explain_method.attention_rollout,
            "xgrad_cam": explain_method.xgrad_cam,
            "attention_grad": explain_method.attention_grad,
        }
        for name, implementation in methods.items():
            with self.subTest(method=name):
                self.assertIs(get_explainable_method(name), implementation)

    def test_unknown_method_raises_value_error(self):
        with self.assertRaisesRegex(ValueError, "Unknown explainable method: unknown"):
            get_explainable_method("unknown")

    def test_standard_models_and_swin_alias_resolve_without_downloads(self):
        for name in (
            "resnet18", "vgg16", "densenet121", "vit_b_32", "vit_b_16", "vit_l_16",
            "swin_v2_t", "swin_v2",
        ):
            resolved = "swin_v2_t" if name == "swin_v2" else name
            constructor = Mock()
            weights = object()
            with self.subTest(model=name), patch(
                f"util.tv_models.{resolved}", constructor,
            ), patch("util.get_model_weights", return_value=SimpleNamespace(DEFAULT=weights)) as get_weights, patch(
                "util.split_transform_from_weights", return_value=("spatial", "normalize"),
            ):
                model, spatial, normalize = get_torchvision_model(name)
                get_weights.assert_called_once_with(resolved)
                constructor.assert_called_once_with(weights=weights)
                self.assertIs(model, constructor.return_value)
                self.assertEqual((spatial, normalize), ("spatial", "normalize"))
            constructor.reset_mock()
            with self.subTest(model=name, pretrained=False), patch(
                f"util.tv_models.{resolved}", constructor,
            ):
                model, spatial, normalize = get_torchvision_model(
                    name, pretrained=False, num_classes=10,
                )
                constructor.assert_called_once_with(weights=None, num_classes=10)
                self.assertIs(model, constructor.return_value)
                self.assertIsNone(spatial)
                self.assertIsNone(normalize)


class AttentionMethodTests(unittest.TestCase):
    class ToyViT(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = torch.nn.Identity()
            first = torch.eye(5).repeat(2, 1, 1)
            first[0, 0] = torch.tensor([0., 1., 0., 0., 0.])
            first[1, 0] = torch.tensor([0., 0., 1., 0., 0.])
            second = torch.eye(5).repeat(2, 1, 1)
            second[:, 0] = torch.tensor([0., 0., 0., 1., 0.])
            self.register_buffer("first", first)
            self.register_buffer("second", second)

        def forward(self, x, output_attentions=False):
            batch = x.shape[0]
            dependency = x.flatten(1).sum(dim=1).view(batch, 1, 1, 1) * 0
            first = self.first.unsqueeze(0).expand(batch, -1, -1, -1) + dependency
            second = self.second.unsqueeze(0).expand(batch, -1, -1, -1) + dependency
            score = (
                2 * first[:, 0, 0, 1] - 4 * first[:, 1, 0, 2]
                + 4 * second[:, 0, 0, 3] + 2 * second[:, 1, 0, 3]
            )
            return SimpleNamespace(logits=torch.stack([score, -score], dim=1), attentions=(first, second))

    def test_rollout_combines_layers_in_order_with_residuals(self):
        saliency, logits = explain_method.attention_rollout(
            self.ToyViT(), torch.ones(2, 3, 2, 2), lambda x: x,
        )
        expected = torch.tensor([[2/3, 2/3], [8/3, 0.]])
        torch.testing.assert_close(saliency, expected.expand(2, -1, -1))
        self.assertEqual(tuple(logits.shape), (2, 2))
        self.assertFalse(saliency.requires_grad)

    def test_attention_gradient_averages_relu_weighted_heads_and_layers(self):
        with torch.no_grad():
            saliency, logits = explain_method.attention_grad(
                self.ToyViT(), torch.ones(2, 3, 2, 2), lambda x: x,
                target_class=[0, 1],
            )
        expected = torch.tensor([[[1., 0.], [3., 0.]], [[0., 4.], [0., 0.]]])
        torch.testing.assert_close(saliency, expected)
        self.assertFalse(logits.requires_grad)

    def test_disconnected_layer_is_reported(self):
        class DisconnectedViT(self.ToyViT):
            def forward(self, x, output_attentions=False):
                result = super().forward(x, output_attentions)
                result.attentions = (result.attentions[0], result.attentions[1].detach().requires_grad_())
                return result

        with self.assertRaisesRegex(ValueError, "connected to logits"):
            explain_method.attention_grad(DisconnectedViT(), torch.ones(1, 3, 2, 2), lambda x: x)

    def test_swin_is_not_mislabeled_as_cls_attention(self):
        for method in (explain_method.attention_rollout, explain_method.attention_grad):
            with self.subTest(method=method.__name__), self.assertRaisesRegex(ValueError, "CLS"):
                method(torch.nn.Identity(), torch.ones(1, 3, 2, 2), lambda x: x, model_name="swin_v2_t")

    def test_torchvision_vit_logits_and_maps(self):
        torch.manual_seed(7)
        model = VisionTransformer(
            image_size=8, patch_size=4, num_layers=2, num_heads=2,
            hidden_dim=8, mlp_dim=16, num_classes=3,
        ).eval()
        torch.nn.init.normal_(model.heads.head.weight)
        for parameter in model.parameters():
            parameter.requires_grad_(False)
        x = torch.randn(2, 3, 8, 8)
        with torch.no_grad():
            expected_logits = model(x)
        for method in (explain_method.attention_rollout, explain_method.attention_grad):
            with self.subTest(method=method.__name__):
                saliency, logits = method(model, x, lambda value: value, target_class=[0, 1])
                torch.testing.assert_close(logits, expected_logits, rtol=1e-5, atol=1e-5)
                self.assertEqual(tuple(saliency.shape), (2, 8, 8))
                self.assertTrue(torch.isfinite(saliency).all())
                self.assertTrue((saliency >= 0).all())

    def test_vit_l_16_gradcam_uses_cls_free_patch_grid(self):
        model = VisionTransformer(
            image_size=224, patch_size=16, num_layers=1, num_heads=2,
            hidden_dim=8, mlp_dim=16, num_classes=3,
        )
        layers, reshape = explain_method.get_gradcam_target_layer(model, "vit_l_16")
        self.assertIs(layers[0], model.encoder.layers[-1].ln_1)
        self.assertEqual(tuple(reshape(torch.zeros(2, 197, 8)).shape), (2, 8, 14, 14))


if __name__ == "__main__":
    unittest.main()
