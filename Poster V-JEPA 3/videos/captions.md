Captions for the site, one per video (same numbers as the poster).

## 1_as_published.mp4

**1. As published, V-JEPA 2 ignores the hit.** V-JEPA 2 sees one second of film, then imagines the next one. A quarter of a second later, where this film stops, its ball has rolled on as if nothing was there: this happens in **88 %** of 130 hits. With no ball in the way (the two views at the bottom), it gives the same answer, and it is right in **87 %**. Later in the second, one of the balls most often fades away, hit or not: see the third film.

Circles: true place of each ball. Dashes: path without the hit. What each model imagines is drawn by a diffusion decoder; the scores are read with a simpler one.

## 2_our_loss.mp4

**2. Our loss looks where the balls move.** Most of a film is a background that does not move. So half of our loss is the mean error over the patches that change (lit here); the other half is the mean over all patches, as in V-JEPA 2. Without our half, the score falls from 59 % to **41 %**.

Circles: true place of each ball. What each model imagines is drawn by a diffusion decoder; the scores are read with a simpler one.

## 3_before_and_after.mp4

**3. The same scene, before and after training.** We retrain only the predictor of V-JEPA 2, on 9,600 simulated films, half of them with a hit. Both balls are then in place in **59 %** of 400 new head-on hits, instead of 0 %. Then the film shows the same scene without a hit: **50 %** in place, instead of 2 %.

Circles: true place of each ball. What each model imagines is drawn by a diffusion decoder; the scores are read with a simpler one.

## 3b_other_trainings.mp4

**3. The same hit, other trainings.** The same films, in the same order, as many steps. **VideoMAE** (Tong et al., NeurIPS 2022) draws the next images itself, in pixels. With its 343 million weights retrained with its own loss, the squared error, both balls are in place in **73 %** of the hits: more than with our model (59 %, 22 million weights retrained). **LoRA** (Hu et al., ICLR 2022) leaves the predictor of V-JEPA 2 as published and trains 1.3 million weights next to it: **49 %** in place. **V-JEPA 2, all retrained:** its encoder learns too, 326 million weights: **75 %**. The film shows one hit; the numbers come from 400 hits.

Circles: true place of each ball.

## 4a_blue_ball.mp4

**4. A blue ball, never hit in training.** The model retrained on red and yellow balls never draws the blue ball blue once it is hit (**0 %**). Retrained on films with random colours, it does in **45 %** of 100 films.

Circles: true place of each ball. What each model imagines is drawn by a diffusion decoder; the scores are read with a simpler one. On the images of the diffusion decoder, the ball would be blue in 63 % of the films, not 45 %.

## 4b_block.mp4

**4. A block, never shown with the hits.** Retrained on hits between two balls, the model lets the red ball go through the block in **88 %** of 200 films. After films with fixed blocks: **0 %**. It then comes back, but it is often drawn blurred, and rarely in the right place (16 %): this film shows a success.

Circles: true place of each ball. What each model imagines is drawn by a diffusion decoder; the scores are read with a simpler one.

## 5_real_films.mp4

**5. Real films: it expects what we showed.** One real film, from [Physics 101](http://phys101.csail.mit.edu/) (Wu et al., BMVC 2016), slowed 3.1 times, with its true ending and two endings that we edited. Over 67 real objects, the model retrained on hits between balls expects the object to go through the box (69 %); after fixed blocks, to be sent back (91 %); after movable blocks, to push the box (79 %).
