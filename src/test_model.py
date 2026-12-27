import torch
from src.model import DRModel, count_params

model = DRModel(pretrained=True)
total, trainable = count_params(model)
print(f"All layers trainable -> total: {total:,} | trainable: {trainable:,}")

model.freeze_backbone()
total, trainable = count_params(model)
print(f"Backbone frozen      -> total: {total:,} | trainable: {trainable:,}")

model.eval()
x = torch.randn(4, 3, 256, 256)
with torch.no_grad():
    out = model(x)
print("Input:", x.shape, "| Output:", out.shape)
print("Output values:", out.tolist())