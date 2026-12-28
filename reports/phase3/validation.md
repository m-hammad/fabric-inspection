# The fault finder on the validation photos

Made by `fabric compare-finders`. The numbers are in validation.json. The version for the app and all limits were chosen on these photos, so the scores are slightly flattering. The honest ones are in final_test.md.

| Version | Faults found | Overlap of a half | Marks right | False alarms per photo | Fit | Names right |
|---|---:|---:|---:|---:|---:|---:|
| simple method | 62% | 26% | 41% | 1.00 | 16% | - |
| moved-0 | 88% | 64% | 85% | 0.18 | 57% | 94% |
| moved-1 | 90% | 55% | 88% | 0.14 | 50% | 95% |
| moved-2 | 90% | 72% | 86% | 0.16 | 61% | 95% |
| plain-0 | 87% | 69% | 94% | 0.06 | 60% | 97% |
| plain-1 | 84% | 66% | 89% | 0.12 | 60% | 96% |
| plain-2 | 87% | 57% | 87% | 0.15 | 55% | 98% |

`moved`: half of the training examples have a fault from another factory put on their cloth. `plain`: trained on the photos as they are. The number is the random seed.

The app uses **moved-1**.

## Does it read the fault or the factory?

| Version | Plain cloth named like the hidden fault | Moved fault keeps its name | Moved fault named after the cloth's factory |
|---|---:|---:|---:|
| moved-0 | 24% | 80% | 8% |
| moved-1 | 22% | 83% | 6% |
| moved-2 | 28% | 80% | 7% |
| plain-0 | 34% | 67% | 15% |
| plain-1 | 32% | 68% | 12% |
| plain-2 | 32% | 68% | 14% |

Without any hint from the cloth, the first column would be about 11% (1 of 9).

## A factory it never saw

| Factory | Photos | Method | Faults found | Overlap of a half | Marks right | False alarms per photo |
|---|---:|---:|---:|---:|---:|---:|
| F1 | 23 | simple method | 57% | 35% | 37% | 0.96 |
| F1 | 23 | never saw this factory | 83% | 26% | 86% | 0.13 |
| F1 | 23 | saw it (the chosen version) | 100% | 70% | 96% | 0.04 |
| F2 | 52 | simple method | 65% | 54% | 64% | 0.46 |
| F2 | 52 | never saw this factory | 44% | 38% | 70% | 0.25 |
| F2 | 52 | saw it (the chosen version) | 82% | 49% | 87% | 0.15 |
| F3 | 22 | simple method | 75% | 17% | 22% | 2.86 |
| F3 | 22 | never saw this factory | 42% | 17% | 22% | 1.82 |
| F3 | 22 | saw it (the chosen version) | 92% | 75% | 92% | 0.09 |
| F4 | 105 | simple method | 44% | 3% | 43% | 0.67 |
| F4 | 105 | never saw this factory | 29% | 7% | 37% | 0.54 |
| F4 | 105 | saw it (the chosen version) | 91% | 51% | 86% | 0.17 |

## When the app shows a name

| Certainty from | Names shown | Shown names right |
|---|---:|---:|
| 0.20 | 100% | 95% |
| 0.25 | 100% | 95% |
| 0.30 | 100% | 95% |
| 0.35 | 100% | 95% |
| 0.40 | 99% | 95% |
| 0.45 | 99% | 95% |
| 0.50 | 98% | 95% |
| 0.55 | 96% | 96% |
| 0.60 | 94% | 97% |
| 0.65 | 92% | 98% |
| 0.70 | 90% | 98% |
| 0.75 | 89% | 98% |
| 0.80 | 85% | 99% |
| 0.85 | 80% | 100% |
| 0.90 | 71% | 100% |
| 0.95 | 55% | 100% |

Chosen: 0.70. Below it the app says that it isn't sure.

## Every kind of fault (chosen version)

| Fault | Faults | Found | Names right |
|---|---:|---:|---:|
| DropStitch | 25 | 100% | 96% |
| Hole | 23 | 78% | 83% |
| Horizontal LineMark | 23 | 96% | 100% |
| Knot | 20 | 100% | 100% |
| Oil Spot | 30 | 67% | 95% |
| Setup | 24 | 92% | 100% |
| Slub | 19 | 100% | 79% |
| Vertical LineMark | 27 | 85% | 100% |
| Yarn Dust | 41 | 95% | 95% |
