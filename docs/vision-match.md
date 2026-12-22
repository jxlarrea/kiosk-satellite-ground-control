# Vision Match

Navigate to **Settings > Vision Match** in the Ground Control app.

Vision Match runs Kiosk Satellite's camera features on Ground Control. The camera and motion detection stay on the kiosk. When something moves, the kiosk sends a camera frame to Ground Control and gets back what is in it.

- **Face Detection:** finds the faces looking at the kiosk, so a face can dismiss or postpone the screensaver.
- **Hand Gestures:** counts the fingers held up on a raised hand for **Show fingers** gestures.
- **Air Swipes:** reads directional hand waves in front of the camera to move between Compass views.
- **Face Recognition:** names the person looking at the kiosk from the faces enrolled on the People page.

A kiosk that is too slow for these models or can't run them, like an Echo Show 5 or an Android 7 tablet, gets the same features as a fast one.

## On the Kiosks

Turn the features on for each kiosk in Kiosk Satellite under **Settings > Ground Control > Vision Match**:

| Kiosk setting | What it does |
| --- | --- |
| Enable Vision Match | Sends the camera's frames to Ground Control for the features below. Needs the camera and Ground Control. |
| Enable Face Detection | Runs Face Detection on Ground Control. With it off, Face Detection runs on the device. |
| Enable Face Recognition | Fills the kiosk's **Face** and **People in view** sensors in Home Assistant. Needs Face Detection on Ground Control. |
| Confirm voices with faces | Accepts a voice under the **Threshold** as the person recognized at the kiosk. Needs Voice Match. See [Confirmed by the Face](voice-match.md#confirmed-by-the-face). |
| Enable Hand Gestures | Runs Hand Gestures on Ground Control. With it off, Hand Gestures runs on the device. |
| Enable Air Swipes | Runs Compass camera air swipes on Ground Control. With it off, air swipes run on the device. |
| Presence sensors | Adds the **Presence** and **Looking at the kiosk** binary sensors to Home Assistant. Off by default. See [Looks](#looks). |

**Dismiss on face** and **Postpone on face** under **Settings > Screensaver > Face Detection** work as they do without Ground Control. So do **Show fingers** gestures under **Settings > Gestures** and **Enable camera air swipes** under **Settings > Navigation**. The kiosk's page on the [Kiosks](kiosks.md) page shows which features each kiosk has on. See [Vision Match](https://github.com/jxlarrea/kiosk-satellite/blob/main/docs/vision-match.md) in the Kiosk Satellite docs for every kiosk setting.

## Looks

A look is one camera frame and what Ground Control finds in it:

- **A frame is sent only after something moves.** The kiosk waits for each face or hand frame's result before it sends the next one. For **Air Swipes**, the kiosk streams a short 15 fps burst of 640x480 JPEGs only while local movement is active and stops as soon as the wave settles.
- **Each frame is a 640x480 JPEG.** Ground Control reads it and runs the models each feature needs.
- **Looks are paced to the machine.** When the models load, Ground Control measures how many face looks and hand looks a second it keeps up with for one kiosk and sends that rate to each kiosk. Kiosks look at most 2 times a second for faces and 4 times a second for hands. With Face Recognition, a kiosk looks up to 5 times a second for the first 2 seconds a face is in view without a name.
- **A look for faces and hands runs both at the same time.** It takes about as long as the slower of the two and not their sum.

With Face Recognition on, the kiosk also looks for faces whenever the screen is on. It still looks only after something moves.

When Ground Control doesn't answer, the kiosk waits to look until it answers again. The models on the device run only for a feature turned off in Kiosk Satellite.

With **Presence sensors** on in Kiosk Satellite, the kiosk's **Presence** and **Looking at the kiosk** binary sensors in Home Assistant follow these looks. Presence is on while a face or a raised hand was seen in the last 30 seconds. Looking at the kiosk is on while a face looks at the screen. The kiosk then looks for faces after motion even with the screen off. See [Presence Sensors](https://github.com/jxlarrea/kiosk-satellite/blob/main/docs/vision-match.md#presence-sensors) in the Kiosk Satellite docs.

Each stretch of time someone is in front of a kiosk is saved as a vision session with what the camera saw, what the kiosk did and how long each look took. See [Vision Sessions](sessions.md#vision-sessions).

## Face Detection

Face Detection finds the faces in a look and whether each one looks at the kiosk. A face looks at the kiosk when the whole face is in the frame, the head is turned 30 degrees or less to either side and the camera doesn't see it from far below or above. A face cut off by the edge of the frame, a chin seen from underneath and the top of a bowed head don't count. Only a face looking at the kiosk dismisses or postpones the screensaver. Only those faces are recognized.

On kiosk frames from 1 to 3 m, a head turned away passed as a face looking at the screen in 10% of frames. With the models on the kiosk it was 82%.

## Hand Gestures

Hand Gestures finds a raised hand in a look and counts the fingers held up. A finger reading counts once two hand looks in a row give the same count. A hand that is blurred while it moves can read as any count for one look, so a single look never runs a gesture. The kiosk then runs the gesture's action after its hold time.

On kiosk frames from 1 to 3 m, the finger count was right in 91% of frames with Light and 96% with Accurate. With the models on the kiosk it was 28%.

**Hand sensitivity** under **Settings > Vision Match > Hand Gestures** sets the smallest hand counted, by the longer side of its box. At the default of 50 that is about 9% of the frame. A smaller hand counts as no hand. It opens no vision session and doesn't reach the kiosk's gestures. Lower it if a hand that is only a small part of the frame, such as one cut off at its edge, shows up in vision sessions. Hands that gave a finger count on kiosk frames were 10% of the frame or more.

## Air Swipes

Air Swipes reads left, right, up and down hand waves for Compass navigation from short 15 fps bursts of 640x480 camera frames. The kiosk's own motion grid stays quiet at idle and sends frames only during active movement.

- **Light** runs a single causal Online TSM-MobileNetV2 stream on a face-anchored 4:3 gesture window (`224x288`), paired with contrast-invariant swept-area kinematics and ballistic trajectory checks to ignore slow return-to-rest hand movements and shirt graphics.
- **Accurate** runs the same face-anchored `224x288` stream at desk and medium range and zooms a second causal TSM stream up to 2x onto distant people or hands (`1.7 to 3 m`) so wrist and finger flicks across the room are read reliably.
- **Only when looking at the screen** uses SCRFD's 3D head yaw and pitch on Ground Control to verify that someone is facing the screen before a swipe commits and tells the kiosk to snooze burst streaming while someone sits nearby turned away.

Bursts that end without an air swipe open no vision session on their own. When an air swipe commits, the vision session keeps the burst's timeline, timings, target Compass view and commit frame.

## Face Recognition

Face Recognition compares each face looking at the kiosk with the faces enrolled on the People page. Enroll each person's face once with a guided capture of about half a minute through a kiosk's camera. See [Face](people.md#face) for the capture.

- **A face is named after two looks in a row above the Threshold** or after one very close match. The best match also has to be clearly ahead of the next person.
- **A recognized face is checked again every 2 seconds.** A face not named yet is checked on every look for its first 2 seconds and once a second after that, so a guest standing at the kiosk costs little.
- **Up to three faces are recognized at once.** The person at the kiosk is the one with the highest score. Someone else becomes the person at the kiosk only after scoring higher two checks in a row or when the person at the kiosk leaves. This keeps it from flipping between two people side by side.
- **Nobody counts as in front of the kiosk** once no face has looked at it for 3 seconds.

- **A light can help a dark face.** With **Face light** on in Kiosk Satellite, Ground Control tells the kiosk when a light would help. See [Face Light](#face-light).

On kiosk frames from 1 to 3 m in bright and dim light, the enrolled person was recognized in every frame where their face looked at the kiosk. In simulated households of six people, nobody was ever taken for someone else.

Ground Control keeps only small pictures of each enrolled face, lined up and 112 pixels wide. Recognition never keeps a frame. The frames kept with vision sessions follow **Keep frames** under [Settings](#settings).

### On the Kiosk and in Home Assistant

- **Sensors:** the kiosk's **Face** sensor shows the person at the kiosk. Its **People in view** sensor lists everyone recognized with the person at the kiosk first.
- **Face event:** the kiosk fires `esphome.kiosk_satellite_face` when someone recognized arrives at the kiosk and when they leave. See [Face](https://github.com/jxlarrea/kiosk-satellite/blob/main/docs/events.md#face) in the Kiosk Satellite docs.
- **Recognition cards:** cards on the kiosk screen show who was recognized and what happened because of it, like the kiosk PIN skipped or Lockdown Mode turned off. See [Recognition Cards](https://github.com/jxlarrea/kiosk-satellite/blob/main/docs/vision-match.md#recognition-cards).
- **Settings that act on faces:** Linked users in Kiosk Satellite's [Users & Roles](https://github.com/jxlarrea/kiosk-satellite/blob/main/docs/users.md) can switch profiles automatically (**Switch profile with Vision Match**), dismiss the screensaver only for allowed users (**Detect faces**), skip the kiosk PIN for recognized administrators (**Skip PIN when an admin is recognized**), turn Lockdown Mode off (**Disable Lockdown Mode for allowed users**) or unlock camera finger gestures and At a Glance tap actions by role.
- **Voices:** with **Confirm voices with faces** on, a voice close to the voiceprint of the person at the kiosk is accepted for them. See [Confirmed by the Face](voice-match.md#confirmed-by-the-face).

A vision session shows who was recognized. It also shows when the kiosk skipped its PIN or turned Lockdown Mode off or on because of who was recognized.

### Face Light

In a dark room a face can score under the Threshold even when it belongs to someone enrolled. With **Face light** on under **Settings > Screensaver > Face Detection** in Kiosk Satellite, the kiosk turns on its screen light or its flashlight for that face. See [In the Dark](https://github.com/jxlarrea/kiosk-satellite/blob/main/docs/screensavers.md#in-the-dark) in the Kiosk Satellite docs for the settings.

Ground Control decides when a light would help. All of these have to be true:

- **The face looks at the kiosk** in the current look.
- **The face is close.** It is at least 10% of the frame's longer side wide, which is about a meter from a tablet's camera and 70 cm from a wide one.
- **The face is dark.** Its average brightness is under 45 out of 255. A face capture refuses a face under the same limit as too dark.
- **The face partly matches someone enrolled.** Its score is at least half the Threshold.
- **The face still has no name** a second after its first check and after at least two checks.

Motion alone, someone passing by, a face far away, a face turned away, a guest and a face in good light never ask for a light. The kiosk also turns the light on by itself when someone touches a screensaver that only allowed users dismiss in a dark room, since Ground Control can't ask for a light for a face the camera doesn't see. In a week of sessions from four kiosks, about 8 in 10 dark faces close to a kiosk were named within a second without any light. Of the dark faces that got a name at all, 98% scored at least half the Threshold on their first look.

The vision session shows **Face light on** with the light the kiosk used and keeps the frame it was turned on for.

### Not a Lock

There is no check for a real person, so a photo or a video of an enrolled person held up to the camera can be recognized as them. Twins, siblings and young children can be mistaken for each other. Use the settings that act on faces to skip steps for your family, not to keep anyone out. Don't unlock doors or disarm an alarm with the Face sensor or the face event. See [Not a Lock](people.md#not-a-lock).

## Vision Models

Each feature has its own Light or Accurate model under **Settings > Vision Match > Models**:

| Feature | Light | Accurate | Default |
| --- | --- | --- | --- |
| Face Detection | SCRFD 2.5G | SCRFD 10G | Accurate on an NVIDIA GPU. Light on a CPU and on an Intel GPU. |
| Hand Gestures | YOLOv10n | YOLOv10x | Accurate on an NVIDIA GPU. Light on a CPU and on an Intel GPU. |
| Air Swipes | Online TSM-MobileNetV2 | Dual-Scale Online TSM-MobileNetV2 + YOLOv10n | Accurate on an NVIDIA GPU, an Intel GPU, an x86 CPU or an Apple M-series chip. Light on other ARM CPUs. |
| Face Recognition | ArcFace MobileFaceNet | ArcFace R50 | Accurate on an NVIDIA GPU, an Intel GPU, an x86 CPU or an Apple M-series chip. Light on other ARM CPUs. |

Both hand models are trained on HaGRIDv2 gestures. What each choice changes:

- **Face Detection:** both models found every face looking at the kiosk on the test set and let the same turned heads through. Accurate takes about 3 times as long, so Light is the default on a CPU.
- **Hand Gestures:** Accurate gets the finger count right more often at 3 m and in dim light, 96% of frames compared to 68%. The hand model runs on every hand look and Accurate is slow on a CPU: 1.8 s a look on an Intel N100, 352 ms on an i9-13900H and 256 ms on a MacBook Pro (M5 Pro). Light is the default on a CPU.
- **Face Recognition:** Accurate recognizes small faces in dim light more often, 93% compared to 71%. After its first 2 seconds in view a face is checked at most once a second, so Accurate is the default on x86 CPUs and Apple M-series chips. It takes 173 ms a face on an Intel N100. A Raspberry Pi and other ARM CPUs use Light.

In the [Vulkan image](installation.md#amd-gpu), Face Detection and Hand Gestures are Accurate by default when the GPU runs the Accurate model in 50 ms or less. Ground Control times both at start.

Each model's row shows its time on this machine once the models load. Changing the Face Recognition model rebuilds everyone's face from the kept pictures, so nobody has to enroll again. Each Face Recognition model has its own **Threshold**.

### Time per Look

A look with every feature on each machine's default models:

| Machine | Vision models | A look with every feature |
| --- | --- | --- |
| Raspberry Pi 4 | Light | 671 ms |
| Intel N100 | Light, Accurate recognition | 292 ms |
| i9-13900H | Light, Accurate recognition | 64 ms |
| MacBook Pro (M5 Pro), in Docker | Light, Accurate recognition | 70 ms |
| Intel N100 with the OpenVINO image | Light, Accurate recognition | 81 ms |
| i9-13900H's Iris Xe with the OpenVINO image | Light, Accurate recognition | 25 ms |
| RTX 3050 | Accurate | 34 ms |
| RTX 4000 SFF Ada | Accurate | 17 ms |
| GB10 | Accurate | 17 ms |

The NVIDIA GPU numbers are with `KEEP_GPU_MEMORY` on. The OpenVINO image runs the vision models on the machine's Intel GPU (see [Intel GPU](installation.md#intel-gpu)). On a Pi 4, Face Detection dismisses the screensaver about a second after a face looks at the kiosk. Hand Gestures feel slow there because a gesture needs more than one look. See [Performance Benchmarks](../README.md#performance-benchmarks) for each feature's time and how it is measured.

### GPU Memory

With every model on Accurate, Vision Match keeps about 0.25 GB of GPU memory on top of Voice Match's or 0.5 GB with `KEEP_GPU_MEMORY`. The models load when the first kiosk asks for a look. Each frame shape a kiosk sends, such as a kiosk in portrait, adds about 0.05 GB. See [GPU Memory](installation.md#gpu-memory).

## Settings

| Setting | Default | What it does |
| --- | --- | --- |
| **Models** | | |
| Face Detection | Accurate with an NVIDIA GPU, else Light | Light or Accurate. See [Vision Models](#vision-models). |
| Hand Gestures | Accurate with an NVIDIA GPU, else Light | Light or Accurate. On a CPU, Accurate lowers the looks a second each kiosk gets. |
| Air Swipes | Accurate with an NVIDIA GPU, an x86 CPU or an Apple M-series chip, else Light | Light or Accurate. Accurate zooms a second causal stream onto distant or off-center hands. |
| Face Recognition | Accurate with an NVIDIA GPU, an x86 CPU or an Apple M-series chip, else Light | Light or Accurate. Faces are rebuilt from their pictures when it changes, so nobody has to enroll again. |
| Runs on | | NVIDIA GPU (CUDA) or CPU. The CUDA option sets it in the same way as the speaker model. |
| Looks a second | | The face looks and hand looks a second one kiosk can get. It is measured on this machine when the models load. |
| **Hand Gestures** | | |
| Hand sensitivity | 50 | From 1 to 100. It sets the smallest hand counted, by the longer side of its box: about 9% of the frame at 50, 13% at 30 and any size at 100. See [Hand Gestures](#hand-gestures). |
| **Frames** | | |
| Keep frames | on | Keeps up to 8 camera frames for each vision session. See [Vision Sessions](sessions.md#vision-sessions). |
| Delete all frames | | Deletes every kept frame right away. The sessions themselves are kept. |
| **Face Recognition** | | |
| Threshold | Accurate 0.3, Light 0.35 | How close a face has to be to count as someone enrolled. Higher means fewer mix-ups and more unknown faces. Each Face Recognition model has its own. |
| Faces enrolled | | People with a face enrolled. |

The **Threshold** is a starting point. If a face is taken for someone else, raise it. If a person is often unknown, enroll their face again on that kiosk or in that light before lowering it a little.
