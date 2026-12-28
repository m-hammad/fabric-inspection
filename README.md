# Fabric inspection

A phone photo of faulty cloth becomes a draft mending entry in a small textile ERP. A PyTorch model
marks the fault, names it, and says when it isn't sure. A person approves or corrects every entry.
A much smaller TensorFlow model does the same inside the phone's browser, without internet.

> **Portfolio project.** The photos are real and come from two open photo sets. The ERP around them
> is made up, and no real company, client or user is involved. See
> [What is real and what is made up](#what-is-real-and-what-is-made-up).

![The app: a photo of cloth with the fault marked, its suggested name, and the draft entry next to it](docs/screenshot.png)

**Video** (2:01, also as a [file](docs/demo.mp4)): the app, the phone page, the test for cheating and the
code behind them. Recorded from the running app, in Chrome on a computer; the phone is drawn around it.

https://github.com/user-attachments/assets/d931d05b-94d1-490c-bbb9-1b714a930bdf

## What it does

- **Finds the fault on a photo**: it draws the outline and suggests one of nine names, such as hole,
  slub or oil spot. Below a certainty limit it says "not sure" instead of guessing.
- **Drafts, but never decides**: each mark becomes a draft entry with the lot, the roll and the
  metre. Somebody approves it, changes it, or says that there is no fault.
- **Refuses bad photos** that are too dark or too blurred, before the model looks at them.
- **Works without internet**: the phone page marks faults in airplane mode, keeps the photos, and
  sends them to the ERP later.
- **Learns from people**: every correction is kept with the old and the new value, and one command
  turns corrections into new training examples.
- **Tests whether the model cheats.** Most kinds of fault in the photo set come from a single
  factory, so a model can score well by recognising the factory. See [the trap](#the-trap). What came
  out: it works for the four factories that it knows, and fails for mills that it doesn't
  ([results](#results)).

![Demo: a photo of cloth becomes a draft that a person approves. On the next photo the model isn't sure, so a person names the fault. Then the phone page marks a fault without internet and sends the photo later](docs/demo.gif)

Recorded in the running app, in Chrome on a computer. The phone page runs in a window of a phone's size.

## Quick start (Windows PowerShell)

You need Docker Desktop.

```powershell
docker compose up --build
```

Open <http://localhost:8005>. The first start makes a database password (never printed), creates the
tables and fills them with made-up suppliers and lots. No key and no account is needed. To try it
without cloth of your own, use one of the photos in [checks/photos](checks/photos).

The phone page is at <http://localhost:8005/phone/>. Open it once, then it also works without
internet. Browsers allow that only on `localhost` or over HTTPS. To use it on an Android phone,
connect the phone by USB cable with USB debugging switched on, and pass the port through:

```powershell
adb reverse tcp:8005 tcp:8005
```

Then open the same address on the phone. The JSON API is described at <http://localhost:8005/docs>.

## The trap

Nine kinds of fault, four factories, and nearly every kind was photographed in only one of them
([photos.md](reports/phase1/photos.md)). Each factory has its own cloth, light and phone. How far
does a model get by looking at those?

<!-- results:trap -->

| What the model sees | Fault named right | Margin of error |
|---|---:|---:|
| The whole photo | 98% | 96% to 100% |
| The same photos with the fault covered by plain cloth | 69% | 62% to 76% |
| Only plain cloth, in training and in the test | 82% | 77% to 87% |
| No picture at all, only the name of the factory | 50% |  |
| No picture at all, only the most common fault as the answer | 19% |  |

<sub>From [phase2/cheating.json](reports/phase2/cheating.json).</sub>

<!-- /results -->

An ordinary classifier for whole photos names nearly every fault right. But when the fault is covered
with plain cloth from the same photo, it still "names" most of them. And a second classifier, which
has never seen a fault, does even better than that from plain cloth alone. So a high score on these
photos says little about whether a model can read a fault.

**What the finder does about it:**

- It never judges the photo as a whole. It decides for every small area whether that is a fault, and
  the plain cloth around the fault, from the same factory, is the counter-example.
- In half of the training examples, the fault was cut out and put on cloth from another factory.
  There, the cloth says nothing about the name.

Three versions were trained each way, with different random seeds. Averages on the validation photos:

<!-- results:moved -->

|  | Trained on the photos as they are | Trained with moved faults |
|---|---:|---:|
| Faults found | 86% | 89% |
| Marks right | 90% | 86% |
| Names right | 97% | 95% |
| Plain cloth is named like the fault elsewhere on the photo (11% would be chance) | 32% | 25% |
| A fault moved to another factory's cloth keeps its name | 68% | 81% |
| It is named after the cloth's factory instead | 13% | 7% |

<sub>From [phase3/validation.json](reports/phase3/validation.json).</sub>

<!-- /results -->

The trick works, and it has a price. Without it, the finder gives plain cloth the hidden fault's name
about three times as often as chance would, and with it about twice as often. A fault that moves to
another factory's cloth keeps its name more often. The price: on ordinary photos a few more names are
wrong, because there the cloth is a useful hint. So the usual score alone would have picked the wrong
training. And the trap is smaller now, but not gone.

**The hardest test: a factory it never saw.** Trained on three factories, tested on the fourth:

<!-- results:unseen -->

| Factory | Found: simple method | Found: never saw it | Found: saw it | Marks right: never saw it | Marks right: saw it |
|---|---:|---:|---:|---:|---:|
| F1 (23 photos) | 57% | 83% | 100% | 86% | 96% |
| F2 (52 photos) | 65% | 44% | 82% | 70% | 87% |
| F3 (22 photos) | 75% | 42% | 92% | 22% | 92% |
| F4 (105 photos) | 44% | 29% | 91% | 37% | 86% |

<sub>From [phase3/validation.json](reports/phase3/validation.json).</sub>

<!-- /results -->

This is the weak spot of the project. For three of the four factories, the finder that had never seen
the factory found fewer faults than the simple method, which needs no training at all. The test is
harsh: nearly every kind of fault comes from a single factory, so a finder that has never seen a
factory has never seen its kinds of fault either, and these photos can't show which of the two hurts
more. For a real mill the lesson is the same: its own photos have to be part of the training first.

## How it works

```mermaid
flowchart LR
    P[Photo] --> Q{"Too dark or<br/>too blurred?"}
    Q -->|yes| R[Ask for a new photo]
    Q -->|no| M["Finder<br/>(PyTorch, runs in ONNX)"]
    M -->|"outline, name, certainty"| D[("PostgreSQL<br/>draft entries")]
    D --> H[A person approves or corrects]
    H --> L["Lots that wait<br/>for mending"]
    H -->|corrections| T[New training examples]
    F["Phone page<br/>(TensorFlow, runs in LiteRT)"] -->|"photos taken offline, later"| Q
    M -.->|teaches| F
```

| Part | How |
|---|---|
| Finder | A pretrained MobileNetV2 as the first half, and a second half written here that brings the answer back to the photo's size. Own training loop: [model.py](fabric/finder/model.py), [train.py](fabric/finder/train.py), [crops.py](fabric/finder/crops.py) |
| In the app | ONNX Runtime, so the app needs neither PyTorch nor TensorFlow: [inspector.py](fabric/inspector.py) |
| Phone model | A smaller network in Keras that learns from the labels and from the finder's answers, shrunk to whole numbers (int8): [fabric/phone](fabric/phone) |
| ERP | FastAPI, PostgreSQL, HTMX. Every correction is kept: [fabric/erp](fabric/erp), [fabric/web](fabric/web) |

Why each choice was made, and what was rejected: [docs/DECISIONS.md](docs/DECISIONS.md). What the
models can and can't do: [docs/MODEL_CARD.md](docs/MODEL_CARD.md).

## Results

The test photos were used once, after every choice had been made. In brackets: the margin of error.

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

<sub>From [phase3/final_test.json](reports/phase3/final_test.json).</sub>

<!-- /results -->

**With cloth from the four factories,** the finder found most faults on photos it had never seen, and
nearly all its names were right. The simple method is clearly behind. But about a quarter of the
finder's marks lie on no labelled fault. That is more than on the validation photos, where its limits
had been chosen. The phone model did about as well: it found a little less and raised fewer false
alarms. With so few photos, that difference may be chance.

**With the second set, both models fail.** Other mills, another camera, and much of the cloth is printed
or finished instead of raw: they miss most faults, and they mark something on most photos of good
cloth. One reason is that most of these faults are of two kinds that the models never learned:

<!-- results:second -->

| Fault in the second set | Known from training | Faults | App: found | Phone: found |
|---|---:|---:|---:|---:|
| Needle mark | no | 547 | 5% | 1% |
| Oil spot | yes | 146 | 54% | 44% |
| Missing yarn | no | 132 | 25% | 6% |
| Hole | yes | 123 | 68% | 43% |

<sub>From [phase3/final_test.json](reports/phase3/final_test.json).</sub>

<!-- /results -->

But the false alarms on good cloth show that new kinds aren't the only reason. Together with the
factory it never saw, the message is clear: before this can help at a new mill, photos from that mill
have to be part of the training. The set was used for this one test. Nothing was changed afterwards to
make it look better.

**When the app shows a name:**

<!-- results:names -->

| When it is sure enough to show a name | Names shown | Shown names right |
|---|---:|---:|
| PyTorch finder (app), the four factories | 89% | 99% |
| TensorFlow model (phone), the four factories | 54% | 99% |
| PyTorch finder (app), second set | 51% | 40% |
| TensorFlow model (phone), second set | 10% | 67% |

<sub>From [phase3/final_test.json](reports/phase3/final_test.json).</sub>

<!-- /results -->

At the four factories, the limit does its job: below it the app says "not sure", and the names that it
does show are nearly always right. On the second set it doesn't. There the finder is often sure and
still wrong, so "not sure" is no protection at a mill that it doesn't know. (Counted are only holes and
oil spots, the two kinds there that it could name.)

**The phone model next to the finder** (validation photos, times on one laptop):

<!-- results:phone -->

|  | Size | Time per photo | Faults found | Marks right | Names right |
|---|---:|---:|---:|---:|---:|
| PyTorch finder, in the app | 2.6 MB | 95 ms | 90% | 88% | 95% |
| Phone model, learned from the labels and the finder (chosen) | 0.3 MB | 11 ms | 82% | 90% | 88% |
| Phone model, learned from the labels only | 0.3 MB | 11 ms | 84% | 86% | 88% |
| The chosen phone model before shrinking to int8 | 0.6 MB | 10 ms | 83% | 89% | 89% |

<sub>From [phase4/phone.json](reports/phase4/phone.json).</sub>

<!-- /results -->

The phone model is about a ninth of the finder's size and more than eight times as fast. It finds fewer
faults and names them less reliably. That is good enough for its job, which is to tell the person at
the loom right away whether the photo shows the fault. The finder looks at the photo again as soon as
it reaches the ERP.

Learning from the finder helped a little at all three photo sizes that were compared, mostly with fewer
false alarms. But every version was trained only once and the margins of error overlap, so that is a
hint and not a proof. Shrinking to int8 cut the file almost in half without a real loss, but on this
laptop it didn't make the model faster. All versions: [phone.md](reports/phase4/phone.md).

### How to read these numbers

- **Found** means that a mark overlaps the labelled fault by at least a tenth (shared area divided by
  joined area). The usual strict rule asks for a half. It is reported too, but most labels here are
  loose rectangles with plain cloth inside, so an exact mark can fail it.
- **Marks that lie on a fault**: the others are false alarms. A method that marks everything finds
  every fault, so the two numbers only mean something together.
- **The simple method** needs no training: it marks every place that looks unlike the rest of the
  same cloth. It is the score to beat.
- **Margin of error**: the photos are drawn again 400 times, and the range holds 95 of 100 results.
  With 142 test photos the ranges are wide, and small differences mean nothing.

## Still open

1. **My own photos.** The command is ready ([see below](#my-own-photos)), the photos aren't taken yet.
2. **A test on a real phone.** So far the phone page has only been tested in Chrome on a computer, with
   and without a connection ([tests/phone_page.mjs](tests/phone_page.mjs)).

## What is real and what is made up

| Real | Made up |
|---|---|
| The photos and their labels, from two open photo sets | Suppliers, lots, rolls and dates in the ERP |
| Every number in the tables, measured by a command in this repository | The people in the menu at the top right |
| | Which work a fault needs (mend, clean, cut out, check) is this project's own assumption |
| | Moved faults in the training examples: a real fault on real cloth, put together by the program |

## Limitations

- **Four factories.** The test photos come from the same four as the training photos, so those scores
  are too good for a fifth factory. The authors say so themselves. On the second photo set, from other
  mills, both models fail.
- **Labels aren't perfect.** Most are rectangles, some faults have no label, and holes and dropped
  stitches look alike even to people.
- **No depth, no touch.** A photo shows what light shows. Shade differences, wrong weights or a wrong
  feel of the cloth can't be found this way.
- **Nine kinds of fault.** Anything else gets one of these names, or "not sure".
- **No sign-in.** Anyone who can open the page can pick a person, so the app listens on this computer
  only.
- **After learning from corrections**, a new model needs new test photos: these were used.

## Train it yourself

You need [uv](https://docs.astral.sh/uv/). A graphics card is used when there is one, but nothing
here needs it: everything was trained on a laptop with four cores, and one version of the finder took
roughly an hour. Every training can be stopped with Ctrl+C, and the same command continues it.

```powershell
uv sync --group train --group phone
uv run fabric download          # both photo sets, about 960 MB, checked against their checksums
uv run fabric photos            # what is in them
uv run fabric simple-method     # the score to beat
uv run fabric cheat-test        # the trap
uv run fabric train-finder      # all ten versions, one after the other
uv run fabric compare-finders   # choose one, on the validation photos
uv run fabric export-finder     # models/finder.onnx
uv run fabric train-phone       # the small model, twice
uv run fabric compare-phones    # choose one, shrink it, put it on the phone page
uv run fabric summary           # write the results into this file
```

`fabric final-test` refuses to run again: the test photos were used. To start over with other choices,
you need other test photos.

**Tests**, with a throwaway database:

```powershell
docker compose --profile test up -d --wait test-db
uv run pytest
uv run fabric check-model       # fails when a new model finds less on a few small photos
```

The phone page has its own test in Chrome: with a connection, without one, and with a bad one. It
needs the running app and [Node.js](https://nodejs.org/):

```powershell
npm install --no-save playwright-core@1.64.0
node tests/phone_page.mjs
```

**Learn from corrections.** The first command writes the corrected photos to `data/corrections`, the
second one trains a version that has seen them:

```powershell
docker compose run --rm learn
uv run fabric train-finder --with-corrections
```

## My own photos

```powershell
uv run fabric own-photos
```

The first time, this makes one folder for each kind of fault and one for plain cloth, in `data/own`.
Put about 50 photos into them and run it again. No model ever trains on these photos, and they stay
out of Git.

<!-- results:own -->

_Not measured yet: `uv run fabric own-photos`._

<!-- /results -->

## Photo sets and licences

Both photo sets are published under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

- **BDFD9**, version 3, by Prious Chandra Nath, Farhin Zahra, Aminul Islam, MD. Meraz Ahasan Shah,
  M. Saef Ullah Miah and M. Mostafizur Rahman.
  Mendeley Data, [doi:10.17632/z49cc7zvfc.3](https://doi.org/10.17632/z49cc7zvfc.3).
  Used for training, choosing and testing. The photos in `checks/photos` and in
  `reports/phase1/same_cloth.jpg` come from it and were made smaller.
- **FabriD**, version 5, by Sabbir Ahmed, Tahmina Islam, Md Shoeb Sardar, Nishat Mahzabin, Khandoker
  Nosiba Arifin, Musad Hasan and Hasibur Rahman.
  Mendeley Data, [doi:10.17632/vncdwps24r.5](https://doi.org/10.17632/vncdwps24r.5).
  Used only for testing.

The first halves of both networks were pretrained on ImageNet by torchvision and Keras. The pages use
copies of htmx and LiteRT.js: see [VENDORED.md](fabric/web/VENDORED.md).

## Project layout

```
fabric/
  data/         downloading, reading and checking the photos, finding the same cloth twice
  finder/       the PyTorch model: network, examples, training, hard tests, export
  phone/        the TensorFlow model: network, training, shrinking to int8
  erp/          tables, made-up lots, and everything people can do with an entry
  web/          the pages, the API, and the phone page
  scoring.py    the yardstick: found, false alarm, right name
  comparing.py  every method through the same rules, with the limits that suit it best
  final_test.py the one use of the test photos
  cli.py        every command
config/         the nine kinds of fault: name, description, suggested work
models/         the finished models and their limits
checks/         a few small photos that every new model must still get right
reports/        every number quoted anywhere comes from here
docs/           DECISIONS, MODEL_CARD
```
