import sys
sys.path.insert(0, '.')
from PIL import Image
import numpy as np
from utils.ood_detector import compute_ood_score

print('--- Test 1: LUNG CT simulation (mostly white/grey) ---')
lung = np.random.randint(80, 200, (224,224,3), dtype=np.uint8)
r = compute_ood_score(Image.fromarray(lung))
print('  is_brain_mri=%s  confidence=%s  greyscale=%s  mean=%s' % (
    r['is_brain_mri'], r['confidence'], r['is_greyscale'], r['mean_intensity']))
print('  reason:', r['reason'])

print('')
print('--- Test 2: BRAIN MRI simulation (dark bg + grey oval) ---')
b = np.zeros((224,224,3), dtype=np.uint8)
for i in range(40,184):
    for j in range(40,184):
        d = ((i-112)/72.0)**2 + ((j-112)/72.0)**2
        if d < 1.0:
            v = int(70 + 100*max(0, 1-d))
            b[i,j] = [v,v,v]
r2 = compute_ood_score(Image.fromarray(b))
print('  is_brain_mri=%s  confidence=%s  greyscale=%s  mean=%s' % (
    r2['is_brain_mri'], r2['confidence'], r2['is_greyscale'], r2['mean_intensity']))

print('')
print('--- Test 3: COLORFUL natural photo ---')
c = np.zeros((224,224,3), dtype=np.uint8)
c[:,:,0]=200
c[:,:,1]=100
c[:,:,2]=50
r3 = compute_ood_score(Image.fromarray(c))
print('  is_brain_mri=%s  confidence=%s  greyscale=%s' % (
    r3['is_brain_mri'], r3['confidence'], r3['is_greyscale']))
print('  reason:', r3['reason'])
