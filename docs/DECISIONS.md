# Decisions

One entry per decision: what was chosen, why, and what was rejected. Phases in order.
All entries are from 2026-12-23 to 2026-12-26.

## Phase 1: the photos, and the yardstick

### The reader stops at every misfit
- A label file that belongs to another photo, an unknown fault, an outline outside the photo, a
  photo that the table doesn't know: the reader collects them all and fails with the list.
- **Why:** a quiet mistake here spoils every result after it, and nobody would notice.
- **Rejected:** skipping what doesn't fit, with a warning in the log.

### Look-alikes are taken out of training and validation, never out of the test
- The authors kept near-identical photos on one side of the split. Our own comparison of the
  cloth's fine structure finds more: the same scene in other colours, and the same piece of cloth
  with another fault on it. 148 such pairs cross the split
  ([photos.json](../reports/phase1/photos.json)). 52 training and 18 validation photos are left out.
- **Why:** a model could score on those photos by remembering the cloth.
- **How the limit was chosen:** two photos from different factories can't show the same cloth. Of
  370,895 such pairs only two are above the limit, and both contain a photo that is in the set
  twice, under two factories.
- **What went wrong first:** one dark fault dominated the comparison, so two different cloths with
  a similar stain looked alike. Capping strong contrasts fixed it.
- **Rejected:** trusting the published split; making a new split (results could no longer be
  compared with anyone else's, and the test photos would no longer be the authors' choice).

### Found means an overlap of a tenth, not of a half
- Overlap is the usual measure (IoU): the area that a mark and a label share, divided by their
  joined area. A fault is found when a mark overlaps it by at least a tenth. A mark that does so
  with no fault is a false alarm.
- **Why not a half, as usual:** nine out of ten labels are rectangles somebody dragged, with plain
  cloth inside. The authors had some faults labelled twice, and for small ones the two people
  reached an overlap of a half in only 31% of the cases, by the photo set's own description. The
  usual limit would reward copying the style of the labels. For the menders it matters that the
  mark leads them to the place.
- **It hides nothing:** the share that also reaches a half is reported in the next column.
- **What went wrong first:** the first rule asked whether a third of the label was marked. Looking
  at the mistakes of the first model showed marks lying exactly on a spot of dust that counted as
  missed, because the rectangle around it was much larger. And a mark over the whole photo found
  everything. The rule was changed after looking at validation photos, before the test photos were
  used, and it applies to every method. The simple method gained more from it than the model.
- **Rejected:** mAP at an overlap of a half, the usual measure for object detection, for the reason
  above.

### Margins of error redraw groups of photos, not photos
- **Why:** five photos of one spot are one piece of evidence. Counting them as five makes a result
  look surer than it is.

### Every method gets the limits that suit it best
- Two limits decide what is marked: how sure the method must be, and how small a mark may be. All 63
  combinations are tried on the validation photos, for the simple method as well as for the models.
- **Why:** otherwise a method could lose only because of a badly chosen limit.
- **What went wrong first:** the best value was at the edge of the range that was tried, more than
  once. That means it may lie outside, so the ranges were made wider until it didn't.

### The yardstick needs no learning
- The simple method marks every place that looks unlike the rest of the same cloth.
- **Why:** if a trained model can't beat that clearly, it isn't worth its trouble.

### The second photo set is only for testing
- FabriD shows other cloth, much of it printed or finished, with folds and from another camera. Some of
  its photos have labelled faults, others show cloth without any fault.
- **Why:** the main set has almost no photo of faultless cloth, and its test photos come from the same
  four factories as the training photos. A user's cloth won't.
- **Weak point:** 20 of its photos were looked at early on, to learn what the set is like. Some of them
  may show the same cloth as photos in the test. Nothing was chosen or changed because of them.

### Photos are refused before the model looks
- The limits for brightness and sharpness were measured on 200 training photos, as they are and
  spoiled on purpose ([photo_quality.json](../reports/phase1/photo_quality.json)).
- **What went wrong first:** the first limit for sharpness was a guess and would have refused good
  photos of smooth cloth. Measuring moved it from 12 to 4.

## Phase 2: can a model cheat?

### An ordinary classifier, on purpose
- It looks at the whole photo and names the fault. That is what most people would build first.
- **Why:** the question is how much of its score comes from the fault, and how much from the cloth,
  the lamp and the phone.

### The fault is covered with cloth from the same photo, not with a grey box
- The patch is the nearest piece of plain cloth of the right size, and it fades in at the edges.
- **Why:** a grey box is something the model has never seen, so its answers would say little. And a
  sharp edge would still show where the fault was, and how large.
- **Weak point:** on some photos, people had pointed at the fault with a red pen or an arrow. When that
  is outside the covered place, it stays visible and may still tell something.

### A second classifier that never sees a fault
- It is trained and tested only on pieces of plain cloth.
- **Why:** the first one was trained with visible faults, so covering them may only confuse it. The
  second one asks the question directly: does the cloth alone give the fault away?
- **Rejected:** heat maps of what a model looks at. They are nice pictures, but no measurement.

### What came out
- With the fault covered, the first classifier still names it right on most photos, although there is
  nothing left to see. The second one, which has never seen a fault, does even better
  ([cheating.md](../reports/phase2/cheating.md)).
- The second one also beats guessing from the factory and the photo's size. So it isn't only the
  phone or the format that gives the name away, but the cloth itself: its colour, its weave, its light.
- **Consequence:** right names prove little on these photos. So the finder is also asked about plain
  cloth, about faults moved to another factory's cloth, and about a factory it never saw (phase 3).

## Phase 3: the fault finder in PyTorch

### Every small area is judged, not the photo as a whole
- The network answers for every square of 4 x 4 pixels: is this a fault, and which one? The plain
  cloth around a fault comes from the same factory, so knowing the factory doesn't help with the
  first question.
- **Rejected:** a classifier for whole photos (see phase 2); a ready-made detector that draws boxes
  (the plan asks for an own network, and a box says little about a line across the whole roll).

### No part of the network may see the whole photo
- MobileNetV2, not V3: V3 has parts that average over the whole photo. Batch normalisation, not
  group normalisation, for the same reason.
- **What went wrong first:** the first version used group normalisation, because it copes better
  with small batches. A test that changes one corner of the photo and expects the opposite corner's
  answer to stay the same failed: every answer knew what the whole cloth looked like.

### Half of the examples get a fault from another factory
- The name of a fault is still easy to guess from the cloth. So the fault is cut out of its photo
  and put on another factory's cloth. Then the cloth says nothing about the name.
- Only what stands out from its own cloth is moved, not the whole rectangle. Otherwise the other
  factory's cloth would come along.
- **Weak point:** some moved faults look artificial. An opening from setting up the loom leaves an
  odd bright piece behind.
- **Rejected:** a second network that tries to recognise the factory while the first one tries to
  hide it (hard to train, and hard to explain).

### Mirrored, but never turned by a quarter
- **Why:** a quarter turn makes a line along the cloth look like a line across it. These are two of
  the nine names.

### Small enough for a laptop without a graphics card
- Examples of 320 pixels, the first layers of the pretrained half stay as they are, a narrow second
  half, and a helper that makes the next examples while the network learns.
- **Why:** ten versions have to be trained. The first draft was about three times slower.
- **Consequence:** the finder looks at photos of at most 768 pixels. Very small specks get lost.

### The best version on the way is judged with its own limits
- **What went wrong first:** the scores during training used the same two limits for every version.
  They preferred step 600 of the first run to step 900. With limits that suit each version, step 900
  was clearly better: training had changed how sure the model is, not only how good it is. Now every
  version is judged like the finished ones.

### Which version the app gets was decided before any result was known
- Of the versions trained with moved faults, the one with the best balance on the validation photos.
  Balance is one number that is high only when both are high: faults found, and marks that are right.
- **Why:** with ten versions and many measures, one can always find a flattering way to choose.

### "Not sure" starts where fewer than 98 of 100 names are right
- The limit is chosen on the validation photos: the lowest certainty from which at least 98% of the
  shown names are right. Below it the app shows no name.
- **Why:** a wrong name costs more than no name, because people tend to believe a filled-in field.
- **What went wrong first:** the goal was 90%. A rehearsal with the first trained version showed that
  the finder reaches that without any limit, so the app would never have said "not sure". The goal was
  raised before the test photos were used.

### ONNX for the app
- **Why:** the app's image needs neither PyTorch nor TensorFlow. The export is checked: the same
  photos must give the same answers ([export.json](../reports/phase3/export.json)).

### What the ten versions showed
All numbers are in [validation.md](../reports/phase3/validation.md).

- **Moved faults help where they should.** All three versions trained with them give plain cloth the
  hidden fault's name less often, and keep the right name more often when a fault moves to another
  factory's cloth. On ordinary photos they get a few more names wrong, because there the cloth is a
  useful hint.
- **The best balance of all belongs to a version without moved faults** (`plain-0`). The app still gets
  the best one with them (`moved-1`), because that rule was fixed before. Choosing by the ordinary
  score would have rewarded knowing the cloth.
- **At a factory it never saw, the finder is weak.** For three of the four factories it found fewer
  faults than the simple method. Part of the reason is the photo set: together with a factory, nearly
  all examples of its kinds of fault are missing. The two causes can't be told apart here.
- **Consequence:** the finder is only meant for mills whose photos were part of its training, and a
  person decides about every entry.

### What the final test showed, and what was not done about it
All numbers are in [final_test.md](../reports/phase3/final_test.md).

- **With the four known factories,** the finder found and named faults about as well as on the
  validation photos, but it raised more false alarms. The limits had been chosen on the validation
  photos, so a step down was to be expected.
- **With the second photo set, both models fail.** Most of its faults are of kinds that they never
  learned. But they also mark something on most photos of good cloth, so the new cloth and the other
  camera matter as well.
- **Being sure doesn't carry over either.** At the four factories, the names above the certainty limit
  are nearly always right. On the second set, most of the finder's were wrong. A limit chosen on known
  cloth says nothing about unknown cloth.
- **Nothing was changed afterwards.** Other limits would have given a nicer number for the second set.
  Then no photos would have been left to tell whether that helps with yet another mill.
- **Consequence:** the next step isn't a larger network. It is photos from more mills.

## Phase 4: the phone version in TensorFlow

### PyTorch does the main work, TensorFlow the phone
- **Why:** for TensorFlow, Google now only fixes critical bugs and updates what it depends on
  ([TensorFlow 2.22](https://developers.googleblog.com/whats-new-in-tensorflow-222/)). LiteRT, the
  part that runs small models on phones, is still being developed further. So each does what it is
  good at.
- **Rejected:** the same model twice, only to name both frameworks.

### The small model learns from the finder, and we measure whether that helps
- For the same picture it gets the label and the finder's answer. The label says "somewhere in this
  rectangle", the finder says which part of it.
- Both versions, with and without help, learn from exactly the same pictures. Otherwise the
  comparison would also measure luck.

### The photo is squeezed into a square
- **Why:** a fixed size makes the model fast and simple. Three sizes are compared. The page gets the
  fastest one that is at most 0.02 below the best, a rule that was also fixed beforehand.
- **Cost:** faults on long photos get distorted. In training the examples are stretched too.

### Whole numbers (int8)
- **What was expected and isn't true here:** files a quarter of the size. A network this small also
  carries a step size for each of its channels, so the file is only cut almost in half
  ([phone.md](../reports/phase4/phone.md)).
- On this laptop it isn't faster either. Many phones have special parts for whole numbers, so it may
  pay off there, but nobody has measured that yet.

### Keras' extra compiling is switched off
- By default Keras compiles the network for the processor before the first step (XLA). That can pay off
  on a graphics card. On this laptop it made every training step much slower.
- **Lesson:** a sensible default isn't always the fast one. A one-minute measurement saved hours.

### The page brings everything along
- The model, the program that runs it and the page itself come from this app, not from a CDN. After
  the first visit the browser keeps them, and the page opens in airplane mode.
- A version number made from the files' contents tells phones when to fetch a new model. A test fails
  when somebody changes a file and forgets it.
- **Rejected:** a native app (out of scope); TensorFlow.js, which would need a second conversion.
- **Weak point:** when a new version brings an additional file, a phone has to open the page once with
  a connection before it works without one again.

### The phone page is tested in a real browser
- **Why:** the first time the whole page ran in a browser, it couldn't look at a single photo, although
  every test in Python had passed. The converted model accepted any number of photos at once. The
  program that runs it in Python allows that, the one in the browser doesn't. Now the model takes
  exactly one photo, and a test checks that as well.
- The browser showed more: the page promised to work without internet before anything was stored, and
  it said nothing when something unexpected went wrong. Reading the code again with a slow connection
  in mind, a long upload would have been started a second time.
- [tests/phone_page.mjs](../tests/phone_page.mjs) goes through all of this, also in CI.
- The scores in phase 4 come from Python, but the browser shrinks a photo in its own way and runs the
  model with another program. So the page's own code also looked at all validation photos in Chrome,
  started by hand, not in CI. It found about as many faults and gave about as many right names as
  Python. Where the two disagreed, it was mostly about a tiny mark, about one spot in one piece or in
  two, or about a name close to the limit from which the page shows it.
- **Lesson:** parts that work one by one don't make a page that works.

### What the comparison showed
All numbers are in [phone.md](../reports/phase4/phone.md).

- **The finder's help:** the balance was better at all three sizes, mostly because of fewer false
  alarms. But each version was trained only once and the margins of error overlap. That is a hint, not
  a proof.
- **The page got the smallest size** (384 pixels). All three versions that learned from the finder were
  within 0.02 of the best one, so the rule took the fastest.
- **The price:** the small model reaches 98 right names out of 100 only where it is very sure. So the
  page shows a name for about half of the faults that it finds, and says "not sure" for the others.
  The mark is what counts on the phone. The name can wait for the finder.

## Phase 5: the ERP around it

### The model fills in a draft, and only a person can approve it
- The database itself refuses an approved entry without a name for the fault and without the person
  who decided.
- **Why:** a wrong draft costs a click, a wrong order costs cloth.
- When a person chooses another fault, the suggested work changes with it. Without this, a dropped
  stitch that was renamed to a hole still said "mend".

### What the model said is never changed
- A person's decision goes into the entry, and every disagreement into a table of its own, with the
  old value, the new value, who and when.
- **Why:** if a correction overwrote the model's answer, nobody could learn from it, or find out
  afterwards how good the model was.

### The phone gives every photo its id
- **Why:** when the connection breaks after sending, the phone can't know whether the photo arrived.
  It sends it again with the same id, and the ERP records it once.

### The phone sends a smaller copy
- The photo is shrunk to 1,600 pixels before it waits on the phone.
- **Why:** the ERP keeps no more than that anyway, and the mill's connection may be weak. An original
  from a good camera could also exceed the ERP's size limit, and would then stay on the phone for ever.
  Hidden details, such as where the photo was taken, are gone as well.

### Saved first, answered second
- FastAPI normally closes the database session after the answer has been sent. If saving failed at that
  moment, the page would already say "approved". So the session ends before the answer goes out.
- A test lets the database fail at the last moment and checks that nobody reads "approved".

### A box drawn by a person replaces the model's marks
- **Why:** the menders look at the photo to find the place. Marks that a person called wrong would send
  them to the wrong one.

### Two models may disagree
- The phone's small model shows its answer at once. When the photo arrives, the finder looks again,
  and the finder's answer becomes the draft.
- **Why:** the phone is for deciding on the spot whether the photo is good. The better model decides
  what is written down.

### Corrected photos count as one more factory
- They are written in the same layout as the training photos, so the same strict reader checks them
  and the same training uses them.
- **Limit:** a model trained with them needs new test photos before anyone can say it got better.

### A menu instead of a sign-in
- **Why:** sign-in isn't what this project shows. The app listens on this computer only, and the
  README says so.

## Phase 6: own photos, CI and documents

### Own photos are scored by name, not by outline
- One folder per kind of fault, so sorting is all the work. The place of the marks is for a person to
  judge, on one large overview picture.
- **Rejected:** drawing outlines for 50 photos. It takes hours, and with 50 photos the margin of error
  is wide anyway.

### CI looks at a few small photos and doesn't train
- Two validation photos of each kind. It fails when a model finds or names more than one fault less
  than before, or raises more than one extra false alarm.
- **Why one is allowed:** another processor rounds a little differently.
- **Limit:** it catches a broken model, not a slightly worse one.

### Nobody copies numbers into the documents
- `fabric summary` writes the tables from the files in `reports/`, and CI fails when they differ.
- **What went wrong first:** as long as two tables in a row were still empty, the command replaced
  everything from the first one to the end of the second, including the text between them. Reading the
  finished README showed it, not a test. Now there is one.

### The CI's checks also ran in Linux before the first push
- They ran in the app's Linux container, on a copy with only the files that Git would hold.
- **What it found:** the phone page's version number is a checksum of its files, taken one after the
  other. Windows and Linux put names with capital letters in a different order, so the number was right
  on Windows and wrong on Linux. Now the names are sorted as plain text, which is the same everywhere.
- **Not covered:** the training code in Linux, and GitHub's own machines.

### The finished model names no folders of the computer it was made on
- PyTorch writes into the file which line of code made each step, with the full folder names. The file is
  public, so `remove_notes` in [export.py](../fabric/finder/export.py) takes these notes out.
- **Checked:** the same steps, the same learned numbers, and the same answers to the last bit on the 18
  photos in `checks/`. The file shrank from 2.58 to 2.36 MB. The results tables still show 2.6 MB, because
  they were measured before.
