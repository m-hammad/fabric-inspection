# Model card

Two models that find faults on photos of undyed or plain cloth: the **finder** (PyTorch, runs in the
app) and the **phone model** (TensorFlow, runs in the phone's browser). Every number here is written
by `uv run fabric summary` from the files in [reports](../reports).

## What they are for

- **Meant for:** drafting mending entries from phone photos of greige or plain knitted and woven
  cloth, at mills whose photos were part of the training, with a person who decides about every draft.
  And for learning how such a model is tested.
- **Not meant for:** deciding on their own whether cloth is good, grading or rejecting rolls, paying
  or blaming anybody, printed or patterned cloth, cameras on a running loom.

## What goes in and what comes out

A colour photo. For each place that looks like a fault: its outline, how sure the model is, and one of
nine names or "not sure". The nine names are in [faults.yaml](../config/faults.yaml). The app refuses
photos that are too dark, too bright or too blurred.

## What they learned from

- **Photos:** 674 training photos from BDFD9 (four factories, two phone models, CC BY 4.0). 52 training
  photos that show the same cloth as a validation or test photo were left out
  ([photos.md](../reports/phase1/photos.md)).
- **Moved faults:** in half of the examples, a fault was put on cloth from another factory, so that the
  cloth doesn't give the name away.
- **Before that:** the first halves of both networks were pretrained on ImageNet.
- The phone model also learned from the finder's answers to the same training photos.

## How good they are

Test photos that were used once, after every choice had been made. In brackets: the margin of error.
[How to read these numbers](../README.md#how-to-read-these-numbers).

<!-- results:final -->

**142 test photos from the same four factories:**

|  | Faults found | By the usual strict rule | Marks that lie on a fault | Names right |
|---|---:|---:|---:|---:|
| simple method | **66%** (57% to 75%) | **25%** (18% to 33%) | **50%** (43% to 58%) | can't name faults |
| PyTorch finder (app) | **87%** (78% to 94%) | **55%** (46% to 64%) | **76%** (67% to 85%) | **95%** (91% to 99%) |
| TensorFlow model (phone) | **82%** (75% to 89%) | **49%** (40% to 58%) | **83%** (76% to 92%) | **93%** (89% to 97%) |

**1139 photos from the second set, with other factories and other cloth:**

|  | Faults found | By the usual strict rule | Marks that lie on a fault | Cloth without a fault left unmarked |
|---|---:|---:|---:|---:|
| simple method | **19%** (15% to 24%) | **3%** (2% to 5%) | **4%** (3% to 5%) | **10%** (8% to 12%) |
| PyTorch finder (app) | **24%** (20% to 28%) | **6%** (5% to 8%) | **4%** (4% to 5%) | **27%** (24% to 30%) |
| TensorFlow model (phone) | **14%** (11% to 18%) | **4%** (3% to 6%) | **6%** (5% to 7%) | **43%** (40% to 47%) |

<sub>From [phase3/final_test.json](../reports/phase3/final_test.json).</sub>

<!-- /results -->

**The second set by kind of fault:**

<!-- results:second -->

| Fault in the second set | Known from training | Faults | App: found | Phone: found |
|---|---:|---:|---:|---:|
| Needle mark | no | 547 | 5% | 1% |
| Oil spot | yes | 146 | 54% | 44% |
| Missing yarn | no | 132 | 25% | 6% |
| Hole | yes | 123 | 68% | 43% |

<sub>From [phase3/final_test.json](../reports/phase3/final_test.json).</sub>

<!-- /results -->

**Every kind of fault in the first set** (with so few photos of each kind, only a rough guide):

<!-- results:kinds -->

| Fault | In the test | App: found | App: named right | Phone: found | Phone: named right |
|---|---:|---:|---:|---:|---:|
| Dropped stitch | 14 | 100% | 93% | 100% | 79% |
| Hole | 15 | 80% | 67% | 40% | 50% |
| Line across the cloth | 15 | 93% | 100% | 100% | 100% |
| Knot | 15 | 100% | 93% | 67% | 90% |
| Oil spot | 14 | 79% | 100% | 100% | 100% |
| Setup fault | 15 | 100% | 100% | 100% | 100% |
| Slub | 15 | 100% | 93% | 100% | 93% |
| Line along the cloth | 33 | 64% | 100% | 70% | 100% |
| Yarn dust | 26 | 92% | 100% | 81% | 95% |

<sub>From [phase3/final_test.json](../reports/phase3/final_test.json).</sub>

<!-- /results -->

**A factory the finder never saw** (trained on three, tested on the fourth, validation photos):

<!-- results:unseen -->

| Factory | Found: simple method | Found: never saw it | Found: saw it | Marks right: never saw it | Marks right: saw it |
|---|---:|---:|---:|---:|---:|
| F1 (23 photos) | 57% | 83% | 100% | 86% | 96% |
| F2 (52 photos) | 65% | 44% | 82% | 70% | 87% |
| F3 (22 photos) | 75% | 42% | 92% | 22% | 92% |
| F4 (105 photos) | 44% | 29% | 91% | 37% | 86% |

<sub>From [phase3/validation.json](../reports/phase3/validation.json).</sub>

<!-- /results -->

**Size and speed** (validation photos, times on one laptop):

<!-- results:phone -->

|  | Size | Time per photo | Faults found | Marks right | Names right |
|---|---:|---:|---:|---:|---:|
| PyTorch finder, in the app | 2.6 MB | 95 ms | 90% | 88% | 95% |
| Phone model, learned from the labels and the finder (chosen) | 0.3 MB | 11 ms | 82% | 90% | 88% |
| Phone model, learned from the labels only | 0.3 MB | 11 ms | 84% | 86% | 88% |
| The chosen phone model before shrinking to int8 | 0.6 MB | 10 ms | 83% | 89% | 89% |

<sub>From [phase4/phone.json](../reports/phase4/phone.json).</sub>

<!-- /results -->

**On the owner's own photos:**

<!-- results:own -->

_Not measured yet: `uv run fabric own-photos`._

<!-- /results -->

## What the finder misses

From looking through its misses on the validation photos, by eye and without counting:

- **Pale faults:** faint oil stains, thin lines that hardly stand out, very small holes.
- **Specks next to a larger spot.** It marks the main one and leaves the small ones out.
- **Another idea of where a fault ends.** When a ladder runs down from a hole, the label covers only the
  hole, and the finder marks both. That counts as a miss and as a false alarm, although the mark points
  at the right place.
- **Faults without a label.** Some of its "false alarms" lie on lines and spots that look like faults,
  but nobody had labelled them.

## When not to trust them

- **Cloth from a mill that wasn't part of the training.** On the second photo set, both models missed
  most faults and marked something on most photos of good cloth. The finder was also often sure of a
  wrong name there, so "not sure" is no protection. The test with a factory that it never saw says the
  same: it needs photos from the new mill and another training first.
- **No mark doesn't mean no fault.** Somebody still has to look at the cloth.
- **Kinds they don't know** get one of the nine names, or "not sure".
- **Things that aren't cloth.** The edge of a table, a lamp or a hand on the photo can be marked.
- **The suggested work** (mend, clean, cut out, check) isn't learned. It is this project's own
  assumption, one line per kind in [faults.yaml](../config/faults.yaml).

## People

The photos show cloth, not people. The app keeps who approved or changed an entry, because an ERP
needs that. The model never sees it, and it says nothing about who caused a fault.

## Making a new version

`fabric check-model` compares it with the last one on a few small photos and fails when it finds less.
That is only a smoke test. A real comparison needs new test photos: the ones above were used.
