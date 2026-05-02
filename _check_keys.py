import timm, torch
from torchvision.models import resnet18

m_timm = timm.create_model('resnet18', pretrained=False, num_classes=3)
m_tv = resnet18(weights=None)
m_tv.fc = torch.nn.Linear(m_tv.fc.in_features, 3)

timm_keys = set(m_timm.state_dict().keys())
tv_keys = set(m_tv.state_dict().keys())

only_timm = timm_keys - tv_keys
only_tv = tv_keys - timm_keys
common = timm_keys & tv_keys

print(f'timm keys: {len(timm_keys)}')
print(f'torchvision keys: {len(tv_keys)}')
print(f'Common: {len(common)}')
print(f'ONLY in timm ({len(only_timm)}):')
for k in sorted(only_timm):
    print(f'  {k}')
print(f'ONLY in torchvision ({len(only_tv)}):')
for k in sorted(only_tv):
    print(f'  {k}')

# Now test loading timm weights into torchvision model
print('\n--- Loading timm weights into torchvision model (strict=False) ---')
timm_sd = m_timm.state_dict()
missing, unexpected = m_tv.load_state_dict(timm_sd, strict=False)
print(f'Missing keys (in tv, not in timm): {len(missing)}')
for k in missing: print(f'  MISSING: {k}')
print(f'Unexpected keys (in timm, not in tv): {len(unexpected)}')
for k in unexpected: print(f'  UNEXPECTED: {k}')
