# Can V-JEPA 2 see a hit coming?

Samy Mancer and Isaac Kinane, MVA, Deep Learning, 2026-2027.

V-JEPA 2 watches one second of film and imagines the next one as vectors. We ask if it expects a ball to stop, or to push, what stands in its way. As published, it does not: a quarter of a second later, its ball goes on as if nothing was there in 88 % of the films with a hit (87 % without a hit, where this is right). We keep its encoder and train its predictor again on simulated hits, then we change what stands in the way: another angle, a block, six obstacles, a real box.

![Three films, one second after the last image](examples/try_it.png)

## Where to start

1. Run `python try_it.py` (see "Install" below): it shows three films to V-JEPA 2 and draws the picture above.
2. Read `train_predictor.py`: how we train the predictor again. This is the heart of the project.
3. Read `vjepa2.py`: the model, an encoder and a predictor.
4. Then `decoder.py` redraws the vectors as images, `read_networks.py` finds the balls in them, and `tables.py` counts the films where both balls are in place.
5. `scenes.py` and `render.py` make the films. `scenes.py` is long: its first lines are enough at first. Each other script answers one question of the report (see the list of commands below).

## Main results

Films where both balls are in place, in % (`python tables.py`, `closest_film.py` and `guess.py`):

| Test | published | from_scratch | ball_hits | hits_and_cameras | hits_and_blocks | copy, with the camera | copy, without | guess |
|---|---|---|---|---|---|---|---|---|
| Head-on hits | 0 | 1 | 64 | 63 | 56 | 65 | 54 | 21 |
| Hits at 9 to 27 degrees | 0 | 0 | 49 | 52 | 43 | 67 | 37 | 19 |
| Hits at 30 to 40 degrees, shown to hits_and_cameras only | 1 | 0 | 23 | 33 | 17 | 19 | 5 | 22 |
| Head-on hits, one ball is blue, never hit in training | 0 | 0 | 0 | 0 | 13 | | | |
| A fixed block | 1 | 0 | 0 | 0 | 18 | | | 28 |

The copy takes the 16 closest training films and averages what follows. The guess sees the last image only, and is judged on one ball. So the network learned the hits it was shown, not a general rule. With the blue ball, when the red ball hits it, a red ball is drawn where the blue one should be in 77 % of the films (`python colour.py read`).

The balls touch when the gap between the path of one ball and the centre of the other is below 2 radii. The limit of the network moves with the camera when the gap is in depth (`python near_misses.py read`). In the last column, head-on hits in place, in %:

| Limit, in radii | in depth, camera high up | in depth, camera low down | sideways, high up | sideways, low down | head-on |
|---|---|---|---|---|---|
| ball_hits | 1.32 | 2.17 | 1.65 | 1.65 | 64 |
| ball_hits_2 | 1.37 | 2.26 | 1.64 | 1.66 | 61 |
| narrow_gap | 1.83 | 2.86 | 1.99 | 1.98 | 61 |
| three_heights | 1.28 | 1.83 | 1.72 | 1.70 | 48 |
| close_calls | 2.08 | 2.51 | 2.12 | 1.91 | 27 |
| hits_and_cameras | 2.01 | 2.46 | 1.87 | 1.77 | 63 |
| hits_and_cameras_2 | 1.99 | 2.35 | 1.91 | 1.82 | 62 |
| hits_longer | 1.38 | 2.21 | 1.62 | 1.57 | 66 |

`hits_and_cameras` keeps its hits and its two limits come closer together. The price: from low down, it now invents a hit in 56 % of the films with a gap of 2.4 radii (20 % before; second run 45 %, 31 % before).

The encoder holds the tilt of the camera: a linear reader finds it with a median error of 2.8 degrees from low down and 2.5 from high up (`python tilt.py read`).

## Install

We used Python 3.12.

    python3.12 -m venv .venv && source .venv/bin/activate
    pip install -r requirements.txt

## Try it: five minutes on a laptop, no graphics card

    python try_it.py

It makes three tables again from the saved readings and compares them with the saved ones. Then it shows three films, picked by hand, to V-JEPA 2, redraws what each network imagines (the picture above) and compares the places of the balls with our saved readings. The first run downloads the weights of V-JEPA 2 (1.3 GB).

    python test_vjepa2.py

Our V-JEPA 2 (`vjepa2.py`) is rewritten. This test shows that it gives the same vectors as the public code.

## The networks

| Name | What the predictor was trained on |
|---|---|
| `published` | nothing more: the weights of Meta |
| `ball_hits`, `ball_hits_2` | 2,400 scenes with and without a hit, from 0 to 27 degrees; the second run has another order |
| `no_hits` | the same scenes, without any hit |
| `from_scratch` | the films of `ball_hits`, but the predictor starts from random weights; the encoder is the one of Meta. It might need more steps |
| `paper_loss` | the same films as `ball_hits`, with the loss of the paper; the others have our help: half of the loss counts only the patches that change |
| `half_the_films` | half of the scenes, so half of the steps too |
| `narrow_gap` | as many scenes as `ball_hits`, but with glancing hits too: the gap goes up to 1.9 radii for a hit (0.9 before) and starts at 2.1 for a miss (2.35 before) |
| `three_heights` | as many scenes as `ball_hits`, with the camera at three heights in equal parts (26 to 62 degrees); it loses hits, and was still learning at the end |
| `close_calls` | the same three heights; two hits of three have a gap of 1.6 to 1.9 radii, all misses 2.1 to 2.4; it loses even more hits, and was still learning at the end |
| `hits_and_cameras`, `hits_and_cameras_2` | `ball_hits` (or `ball_hits_2`), then 4,800 more steps: three scenes of four from `close_calls`, one from `ball_hits` |
| `hits_longer` | `ball_hits`, then 4,800 more steps on its own films: the control of `hits_and_cameras` |
| `hits_and_blocks`, `movable_blocks` | `ball_hits`, then 800 scenes: 400 with a block that is fixed, or that the ball pushes, 300 with balls of new colours (not blue), 100 as before |
| `hits_again` | `ball_hits`, then as many steps on 800 of its own scenes: the control of `hits_and_blocks` and `movable_blocks` |

A name that ends with `_2` is a second run. The networks without a second name were trained once.

## Which script makes which number of the report

These commands read the files of `results/`. They need no film and no graphics card.

| In the report | Command |
|---|---|
| Table 1 and section 4.1: balls in place, half the error, by speed, after 0.25 second, 4 images per second, the four other tests | `python tables.py` |
| Table 1, the guess (five minutes) | `python guess.py` |
| Table 1, the copy of the 16 closest training films (one minute) | `python closest_film.py` |
| Table 1, a program given the rule of the hit (one minute) | `python rule.py read` |
| 4.1, the colour drawn at the place of the blue ball | `python colour.py read` |
| Figure of section 4.2: limits, share of hits at each gap, angles (one minute) | `python near_misses.py read` |
| 4.2, the tilt that the network acts as if it had; the ball in front or behind (one minute) | `python assumed_tilt.py` |
| 4.2, the tilt read in the encoder | `python tilt.py read` |
| 4.2, one threshold on the gap in the image separates hits and misses (one minute) | `python simple_reader.py` |
| Section 4.3 and its figure: a block, six obstacles | `python tables.py`, then `python figures.py` for bars |
| Table 2 and section 4.4: real objects and two real boxes | `python real_box.py read` |
| Another reading of the vectors, without our decoder (not in the report) | `python probe.py read` |

## Make everything again

On a laptop, about 4 seconds per scene:

    python render.py textures                                     # photos of floors and walls
    python make_films.py training 40000 100                       # then 40001 to 40023, and the other numbers given at the top of make_films.py
    python make_films.py decoder 1 160                            # then 2 and 3; "decoder 1 160 whole" for the target of Meta
    python make_films.py test head_on 200                         # head_on_4fps: 200; angle_9_27 and angle_30_40: 150; the other tests: 100
    python make_films.py obstacles 100
    python near_misses.py films one_camera 100                    # then two_cameras 80 and along_view 80
    python real_box.py films                                      # then follow and endings

With a graphics card, 82 minutes on one Nvidia T4 for `ball_hits` (`results/training.json` has the loss and the time of each of our trainings):

    python decoder.py                                             # the decoder that redraws the vectors; "decoder.py whole" for the target of Meta
    python train_predictor.py ball_hits
    python train_predictor.py ball_hits_2 --seed 1
    python train_predictor.py no_hits --only-misses --passes 8
    python train_predictor.py paper_loss --share 0
    python train_predictor.py half_the_films --packs half_the_films
    python train_predictor.py narrow_gap --packs narrow_gap                             # films: make_films.py training 42000 to 42023
    python train_predictor.py close_calls --packs close_calls                           # films: 43000 to 43023
    python train_predictor.py three_heights --packs three_heights                       # films: 44000 to 44023
    python train_predictor.py from_scratch --from-scratch
    python train_predictor.py hits_and_cameras --packs close_calls --half-with hits_and_close_calls --start ball_hits
    python train_predictor.py hits_longer --packs hits --half-with hits --start ball_hits
    python train_predictor.py hits_and_blocks --packs blocks --start ball_hits             # the second runs start from ball_hits_2, with --seed 1
    python train_predictor.py movable_blocks --packs movable_blocks --start ball_hits
    python train_predictor.py hits_again --packs hits_again --start ball_hits

    python read_networks.py head_on published,no_hits,ball_hits,ball_hits_2            # then the other tests; "head_on published whole"; "head_on_4fps published"
    python near_misses.py find one_camera published,no_hits,ball_hits,ball_hits_2      # then the other networks, two_cameras and along_view
    python rule.py find encoder
    python probe.py train published                               # then ball_hits
    python tilt.py find
    python colour.py find published,no_hits,ball_hits,ball_hits_2,hits_again,hits_and_blocks
    python real_box.py measure                                    # it needs the weights of all its networks

This folder is a shorter version of the code that we ran. We checked that it draws the same scenes, that it gives the same first losses for `ball_hits`, `paper_loss`, `no_hits` and `hits_again`, and that `hits_and_cameras` and `hits_longer` take the scenes in the same order. We did not train the networks a second time with it: the results are the ones of our first code.

The column names of the tables say which networks we read on each test. The encoded films take 17 MB of disk per scene, 40 GB for `ball_hits`.

Our films were made with MuJoCo 4.2.0, on Linux. On a Mac the shadows are a little smaller: on seven scenes, 0.2 to 4.2 % of the pixels change by more than 12 grey levels. Versions 3.3.7 and 3.4.0 of MuJoCo also place the photo of the floor differently (up to 53 % of the pixels), so `make_films.py` prints a warning if the version is not ours.

We first drew the 80 scenes of `two_cameras` (a gap in depth) on a Mac: the limits of `ball_hits` were then 1.29 (high up) and 2.07 (low down). The largest difference with the same scenes drawn on Linux, 0.096 radius, was below the 0.1 that we allowed, so our rule, written before, kept the numbers of the Mac. After seeing both, we chose to give those of Linux (1.32 and 2.17), because the training films were drawn on Linux.

## Files

`scenes.py` draws the scenes and gives the exact motion. `render.py` makes the images with MuJoCo. `weights/` holds the decoder and three of our predictors (145 MB). `results/readings/TEST.npz` has the place of each ball in each imagined film; we kept what the tables use.

Not in this folder: the other copies without the camera (the best ones get 40 % at 9 to 27 degrees and 16 % at 30 to 40), Physion, the real billiard match, the films of one ball alone (how far too fast it goes at 4 images per second), and our first films, where the camera gave the future away. They are side checks of the report.

Films and photos of others: Physics 101 (Wu et al., 2016) is downloaded from its page by `real_box.py`. The photos of floors and walls come from Poly Haven (CC0).
