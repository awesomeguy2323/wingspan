# WINGSPAN: style guide

![colour script](images/colour_script.jpg)

## One sentence
A cold, nearly monochrome night painting that is torn open by one impossible flare of warm light.

## What the references taught
| Source | What works | What Wingspan takes |
|---|---|---|
| Ghost Stride (Dardo) | Near-black cool shadows with a few hard painted rim strokes; one saturated accent per frame; paint locked to surfaces felt "like a painted statue", so paint is re-laid over time; flat hand-drawn 2D effects glue paint to 3D | Paint locked to surfaces for form, living light re-struck on 2s, crisp flat 2D effects |
| Arcane (Fortiche) | Painted textures carry the form; effects drawn by hand; depth from layered paintings | Hand-built textures, layered painted distance, drawn effects |
| Spider-Verse | A bold colour key per beat; timing as a style choice; impact frames | One colour key per act; two graphic frames at the snap |
| Predator: Killer of Killers | Cool grey-blue worlds, flat shapes at violent moments | Restraint, then one graphic colour event |
| Mielgo (Jibaro, The Witness, Marathon) | Camera-aware light, hard directions, confident blocks of colour | Each shot lit as its own painting |
| Blood, Sweat & Tears / PARANOIA | Eyes burning out of blue dark; complementary punch, speed strokes | Warm eyes against blue-black |
| Kuindzhi nocturnes | One tiny exact light in a huge dark field | Value discipline in the first and last acts |
| Io and eyed hawk-moths | Dull bark forewings hide vivid eyes; a sudden lift, then rhythmic pumping | The plain / blazing contrast and the pulsing display |
| Long-eared bats | Huge ears, lit membrane showing finger bones | A silhouette you can read at any size |

## Colour keys
| Act | Darks | Lights | Accent | Rule |
|---|---|---|---|---|
| 1 Alone | `#04060d` `#0b1430` | `#2c4a73` mist, `#bfe3ff` moon | none | no warm pixel anywhere |
| 2 Hunt | `#03040a` `#140c22` | `#8fd6ff` sonar | cold cyan | contrast rises, hue stays cold |
| Last instant | as act 2 | as act 2 | one slit of gold | the first warmth in the film |
| 3 Eyes | `#12031f` | `#fff4d6` `#ffb52e` `#ff4d1f` `#ff2a78` | `#27e4d4` iris ring | everything the eyes can see turns warm |
| 4 Small | as act 1 | as act 1 | dying motes, one gold wink | silence in colour |

## Paint studies (all painted by our own brush engine)
![paint studies](images/paint_studies.jpg)

## Paint rules
1. Every stroke is laid by our own bristle-brush engine, either on the 3D surface or in wing space. Nothing is a filter
   over a finished render.
2. Stroke direction follows form: along bark, along fur, along wing veins, around the eye rings.
3. Each material is painted in three values (shadow, body, light) plus a thin hard rim. Terminators break into brush
   shapes through a painted normal map.
4. Edges are sharp on the subject and soft and broad in the distance.
5. Surface paint never swims. Only living light (the eyes, flames, effects) is redrawn, deliberately, on 2s.

## Light
- The moon is the only light that casts shadows. It is cool and mostly a rim.
- The two eyes are separate light channels, so every surface can be tinted with its own warm painted ramp: gold facing
  the light, vermilion and magenta turning away, violet in shade.
- Light in air is painted: moon shaft, glow around sources, rays from the irises, a pool that mirrors it all.

## The eyes
Concentric, almost geometric (gold ring, black ring, turquoise iris, violet pupil, two white catch-lights), broken by
thousands of living flame strokes and carried on colossal wings of drawn light. They behave like eyes: they open,
blink once, then turn to find the hunter.

## Effects vocabulary
| Beat | Effect |
|---|---|
| The hunt | Sonar as brushed cyan arcs, plus a sphere of "sound" that draws the edges of whatever it touches; the first call heard sweeps across the bark |
| Dive | Curved brush speed strokes |
| Last instant | The forewings part like lids over a slit of gold |
| Snap | Shards of coloured light, one inked frame, one frame of eyes sketched in light on black |
| Eyes | Shockwave across the forest, embers, rising sparks, rings on the water at each pulse |
| Flight | Ribbons of light streaming from the hunter's wings |
| Fold | The wings close like eyelids; motes settle |

## Shape language
- Moth: round, soft, small. Fur mane, big dark eyes, feathered antennae, scalloped bark-like forewings.
- Bat: long blades and hooks. Great ridged ears, finger struts, scalloped membrane.
- Forest: tall verticals that frame, then become silhouettes against the eyes. One broken snag over a black pool.

## Beats and staging
| Seconds | Shot | What it does |
|---|---|---|
| 0.0 – 4.0 | Alone | From the moon down to a broken snag over black water; one shaft of light finds something small |
| 4.0 – 6.5 | Listening | Macro. A far call brushes across the bark; the antennae whip up; the crickets stop |
| 6.5 – 8.5 | The hunter | A shape crosses the moon, banks, and comes straight at the lens |
| 8.5 – 10.7 | Dive | Over its shoulder, calls quickening, the quarry marked by moonlight |
| 10.7 – 12.0 | The last instant | Time stretches. Jaws. The forewings part on a slit of gold |
| 12.0 – 12.25 | Snap | Wings fling open; one inked frame; one frame of light sketched on black |
| 12.25 – 16.25 | The eyes | The forest is lit by two eyes taller than its trees; they blink, then find the hunter |
| 16.25 – 18.0 | Flight | The bat flees across the blaze trailing ribbons of light |
| 18.0 – 19.5 | Fold | The wings close like eyelids and take the light with them |
| 19.5 – 22.0 | Small again | A small plain moth, a shiver, a title brushed on, one gold wink |

## Camera and motion
- 2048 x 858 (2.39:1), 24 fps, motivated and eased moves; any frame should hold as a poster.
- Moon, then moth: the film opens on the light and finds the small thing under it.
- The bat is first read as a shape against the moon; later as a shape against an iris. The two images rhyme.
- Stillness before violence: time stretches, holds, then snaps open in two frames, overshoots and settles.
- Motion blur is a 180-degree shutter, except where a wing would cross much of the picture in one frame. Those
  frames get a shorter shutter and finer time steps (`src/anim/shutter.py`), so the wing stays a drawn shape with a
  streak instead of breaking into copies.
- The fleeing bat takes longer strokes and banks toward the lens, so both wings read against the eyes.

## Sound
- The forest is the instrument: crickets, water, wind, one owl. The crickets stop when the moth hears the bat.
- The bat's sonar, pitched into hearing, is the clock of the chase: sparse while searching, faster closing, a terminal
  buzz that stretches and drops as time dilates.
- Near silence before the snap. The flare is the first full-spectrum sound in the film.
- Moth theme: a four-note celesta figure (A, D, F, E). When the eyes open it returns in horns and choir, in the major.
  It ends small again.

## Quality bar
Clean silhouettes; no swimming, flicker, banding or clipping; true motion blur on moving things; mix at -16 LUFS with
true peak under -1.5 dBTP.

## How it is built
Own Python brush engine (textures, backdrops, effects) → Blender EEVEE with a custom painted-light shader (3D pass and
mirrored pool pass) → own compositor (painted sky and distance, water, air, eyes, effects, grade) → FFmpeg.
