import torch
import torch.nn as nn
import timm


class DRModel(nn.Module):
    def __init__(self, backbone="efficientnet_b0", pretrained=True):
        super().__init__()
        self.net = timm.create_model(backbone, pretrained=pretrained, num_classes=1)

    def forward(self, x):
        return self.net(x).squeeze(1)  # (B, 1) -> (B,)

    def freeze_backbone(self):
        """Train only the final layer."""
        for p in self.net.parameters():
            p.requires_grad = False
        for p in self.net.get_classifier().parameters():
            p.requires_grad = True

    def unfreeze_all(self):
        for p in self.net.parameters():
            p.requires_grad = True


def count_params(model):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable

def load_checkpoint(path, map_location="cpu"):
    """Return (state_dict, meta). Accepts the old plain state_dict and the new dict format."""
    ckpt = torch.load(path, map_location=map_location, weights_only=False)
    if isinstance(ckpt, dict) and "state_dict" in ckpt:
        return ckpt["state_dict"], {k: v for k, v in ckpt.items() if k != "state_dict"}
    return ckpt, {}
