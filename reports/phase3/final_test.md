# The final test

Made by `fabric final-test`, which runs only once. The numbers are in final_test.json. In brackets: the margin of error (95 of 100 redraws of the photos).

## 142 test photos from the same four factories

| Method | Faults found | Overlap of a half | Marks right | Names right |
|---|---:|---:|---:|---:|
| simple method | 66% (57% to 75%) | 25% (18% to 33%) | 50% (43% to 58%) | - |
| PyTorch finder (app) | 87% (78% to 94%) | 55% (46% to 64%) | 76% (67% to 85%) | 95% (91% to 99%) |
| TensorFlow model (phone) | 82% (75% to 89%) | 49% (40% to 58%) | 83% (76% to 92%) | 93% (89% to 97%) |

| When it is sure enough to show a name | Names shown | Right |
|---|---:|---:|
| PyTorch finder (app) | 89% | 99% |
| TensorFlow model (phone) | 54% | 99% |

## Every kind of fault (the PyTorch finder)

| Fault | Faults | Found | Names right |
|---|---:|---:|---:|
| DropStitch | 14 | 100% | 93% |
| Hole | 15 | 80% | 67% |
| Horizontal LineMark | 15 | 93% | 100% |
| Knot | 15 | 100% | 93% |
| Oil Spot | 14 | 79% | 100% |
| Setup | 15 | 100% | 100% |
| Slub | 15 | 100% | 93% |
| Vertical LineMark | 33 | 64% | 100% |
| Yarn Dust | 26 | 92% | 100% |

## 1139 photos from the second set

| Method | Faults found | Marks right | Cloth without a fault left unmarked |
|---|---:|---:|---:|
| simple method | 19% (15% to 24%) | 4% (3% to 5%) | 10% (8% to 12%) |
| PyTorch finder (app) | 24% (20% to 28%) | 4% (4% to 5%) | 27% (24% to 30%) |
| TensorFlow model (phone) | 14% (11% to 18%) | 6% (5% to 7%) | 43% (40% to 47%) |
