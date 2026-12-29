<h1 align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/banners/ks_banner_dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="assets/banners/ks_banner_light.svg" />
    <img alt="Kiosk Satellite for Home Assistant" src="assets/banners/ks_banner_default.svg" width="650" />
  </picture>
</h1>

<p align="center">
<a href="https://github.com/jxlarrea/kiosk-satellite-ground-control/stargazers"><img src="https://kiosksatellite.com/badges/ground-control/stars.svg" alt="Stars"></a>
<a href="https://github.com/jxlarrea?tab=packages&repo_name=kiosk-satellite-ground-control"><img src="https://kiosksatellite.com/badges/ground-control/downloads.svg" alt="Downloads"></a>
<a href="CHANGELOG.md"><img src="https://kiosksatellite.com/badges/ground-control/version.svg" alt="Version"></a>
<a href="https://github.com/jxlarrea/kiosk-satellite-ground-control/actions/workflows/images.yml"><img src="https://kiosksatellite.com/badges/ground-control/build.svg" alt="Build"></a>
</p>

<p align="center">
<a href="https://my.home-assistant.io/redirect/supervisor_add_addon_repository/?repository_url=https%3A%2F%2Fgithub.com%2Fjxlarrea%2Fkiosk-satellite-ground-control"><img src="https://img.shields.io/badge/Home%20Assistant-App-18bcf2?style=for-the-badge" alt="Home Assistant app"></a>
<a href="https://github.com/users/jxlarrea/packages/container/package/kiosk-satellite-ground-control"><img src="https://img.shields.io/badge/Docker-amd64%20%7C%20arm64-b39ddb?style=for-the-badge" alt="Docker amd64 and arm64"></a>
<a href="docs/installation.md#nvidia-gpu"><img src="https://img.shields.io/badge/NVIDIA-CUDA-76b900?style=for-the-badge" alt="NVIDIA CUDA"></a>
<a href="docs/installation.md#intel-gpu"><img src="https://img.shields.io/badge/Intel-OpenVINO-0071c5?style=for-the-badge" alt="Intel OpenVINO"></a>
<a href="docs/installation.md#amd-gpu"><img src="https://img.shields.io/badge/AMD-Vulkan-ed1c24?style=for-the-badge" alt="AMD Vulkan"></a>
</p>

<p align="center">
<a href="https://buymeacoffee.com/jxlarrea"><img src="https://img.shields.io/badge/Buy%20Me%20A%20Coffee-FFDD00?style=for-the-badge&logo=buy-me-a-coffee&logoColor=black" alt="Buy Me A Coffee"></a>
</p>

Ground Control is a companion service for [Kiosk Satellite](https://github.com/jxlarrea/kiosk-satellite). It runs on a computer or server in your home and handles the voice and vision processing that kiosks don't have the computing power for. Install it as a Home Assistant app or run it in Docker on CPU (ARM and x86_x64) or GPU (CUDA, Vulkan and OpenVINO).

Kiosk Satellite Ground Control currently has three components. **Voice Match** handles speaker voice recognition, trimming, wake word alignment and isolation. **Vision Match** handles face detection, hand gestures and face recognition. **Fleet Management** handles settings sync and automatic kiosk backups.

<p align="center">
  <a href="assets/screenshots/people.png"><img src="assets/screenshots/people.png" alt="Ground Control People" width="650" /></a>
</p>

## Voice Match

Voice Match is Ground Control's first set of features. It identifies who is speaking and keeps only their voice in the command.

### Recognition

Recognition identifies the speaker from the voiceprints of the people enrolled. On the People page, enroll each person once on every device model they talk to. After that, the speaker is known about a second into each command.

Each kiosk gets a Speaker sensor in Home Assistant. You can also set a kiosk to answer only the users allowed on that kiosk under **Users & Roles** in Kiosk Satellite. To pass the speaker to an LLM conversation agent, paste the template from **Settings > System > Tell your assistant who is speaking** into the agent's instructions. "My calendar" or "my list" then means the speaker's.

<p align="center">
  <a href="assets/screenshots/timeline.png"><img src="assets/screenshots/timeline.png" alt="Ground Control Session Timeline" width="650" /></a>  
</p>

### Trimming

Turn on **Enable Trimming** in Kiosk Satellite and the kiosk sends all of its microphone audio. Ground Control sends back only the speech of the person who said the wake word. A TV or another person talking before, between and after their words is cut out. Long pauses are shortened. The command ends once the user stops talking, no matter what the TV is doing. "Turn on the (TV talking) kitchen lights" reaches the assistant as "turn on the kitchen lights".

Trimming doesn't simply end the command when someone else starts talking because that would lose whatever the user says after the other voice. It cuts the other voice out and keeps the user's words on both sides of it.

<video src="assets/videos/voice-match-trimming.mp4" controls width="100%"></video>

https://github.com/user-attachments/assets/985faf93-9b86-48ce-bbda-41d91d0a1b49

### Wake Word Aligner

If **Talk right after the wake word** is on in Kiosk Satellite, the command's audio starts the moment the wake word is recognized. That happens before the word is over. The end of the wake word then reaches the assistant in front of the command. For example, the "xa" of "Alexa" turns "what time is it" into "So what time is it".

With the Wake Word Aligner, the command starts where the wake word ends. It works with any wake word and any wake word engine, since only the wake word's text is needed. It needs Trimming and is on by default. See [Wake Word Aligner](docs/voice-match.md#wake-word-aligner).

### Isolation

Trimming leaves other voices out between the user's words. Isolation uses the user's voiceprint to also remove other voices where they overlap the user's. Turn it on under **Settings > Voice Match**. It needs the Accurate speaker model. To turn it off for one kiosk, use **Enable Isolation** in Kiosk Satellite.

Isolation processes a whole turn after the user stops talking. For a five-second command, it took 50 to 101 ms on the NVIDIA GPUs we tested. See [Performance Benchmarks](#performance-benchmarks).

<video src="assets/videos/voice-match-isolation.mp4" controls width="100%"></video>

https://github.com/user-attachments/assets/4485f1fc-af2a-4d17-a7de-2b0b3ebe7f3f

## Vision Match

Vision Match runs Kiosk Satellite's camera features on Ground Control. The camera and motion detection stay on the kiosk. When something moves, the kiosk sends a camera frame to Ground Control and gets back what is in it. A kiosk that is too slow for these models or can't run them, like an Echo Show 5 or an Android 7 tablet, gets the same features as a fast one. Turn it on for each kiosk in Kiosk Satellite under **Settings > Ground Control > Vision Match**. See [Vision Match](docs/vision-match.md).

### Face Recognition

Enroll each person's face once on the People page with a guided capture of about half a minute through a kiosk's camera. After that, the kiosk's **Face** sensor in Home Assistant shows who is at the kiosk and its **People in view** sensor lists everyone recognized. With Kiosk Satellite's settings you can then:

- Switch the kiosk's active user profile automatically under **Users & Roles**.
- Dismiss the screensaver only for the users allowed on that kiosk.
- Skip the kiosk PIN for recognized administrators or turn Lockdown Mode off for allowed users.
- Accept a voice that is close to someone's voiceprint when their face is at the kiosk.

Cards on the kiosk screen show who was recognized and what happened because of it. A Face event in Home Assistant fires when someone arrives at the kiosk and when they leave. Ground Control keeps only small pictures of each enrolled face.

<p align="center">
  <a href="assets/videos/vision-match-demo-lossy.gif"><img src="assets/videos/vision-match-demo-lossy.gif" alt="Ground Control Vision Match" width="650" /></a>
</p>

### Face Detection

The faces looking at the kiosk are found on Ground Control, so a face can dismiss or postpone the screensaver. A face looking at the screen is told apart from a head turned away. On kiosk frames from 1 to 3 m, a head turned away passed as a face looking at the screen in 10% of frames. With the models on the kiosk it was 82%.

### Hand Gestures

For Show fingers gestures, the fingers held up on a raised hand are counted on Ground Control. On the same frames the finger count was right in 91 to 96% of frames, compared to 28% with the models on the kiosk. **Hand sensitivity** under **Settings > Vision Match** sets the smallest hand that counts, so a hand cut off at the edge of the frame doesn't trigger a gesture.

## Fleet Management

Fleet Management adds always-on fleet coordination and scheduled configuration backups to Ground Control. Turn it on for each kiosk in Kiosk Satellite under **Settings > Ground Control > Fleet Management**.

### Settings Sync

One kiosk leads each fleet under **Settings > Fleet Management** in Kiosk Satellite, while Ground Control holds that fleet's saved settings snapshot, profiles, plugins, custom wake word models and Native Dashboards. You can run multiple independent fleets on the same Ground Control server, such as one fleet for wall tablets and a second fleet for headless speakers. Followers stay in sync and can edit Native Dashboards even while their leader kiosk is offline or unavailable. If a leader kiosk is replaced or no longer available, promote another connected kiosk with **Change leader** in Ground Control under **Settings > Fleet** without re-inviting followers.

### Automatic Backups

Ground Control asks every opted-in kiosk for a full Kiosk Satellite configuration export (including credentials and Native Dashboards) on the schedule configured under **Settings > Backups**. Automatic Backups works for fleet leaders, followers and standalone kiosks alike. Download individual kiosk backups or trigger one immediately from the **Backups** tab of each kiosk's page. Kiosk backups are also included inside Ground Control's own ZIP backups.

## Performance Benchmarks

<details>
<summary><strong>Voice Match</strong></summary>
<p></p>

For a five-second command, the **End of command** row shows the processing delay from Trimming and optional Isolation. Recognition and the Wake Word Aligner run while you speak. Isolation requires Accurate.

#### CPU

| | Raspberry Pi 4 | Intel N100 | Intel N100 | i9-13900H | MacBook Pro (M5 Pro) |
|---|---|---|---|---|---|
| Speaker model | Light | Light | Accurate | Accurate | Accurate |
| Recognition | 95 ms | 18 ms | 276 ms | 29 ms | 25 ms |
| Trimming | 4 ms | <1 ms | 138 ms | 16 ms | 12 ms |
| Wake Word Aligner | 50 ms | 15 ms | 15 ms | 4 ms | 10 ms |
| Isolation | Needs Accurate | Needs Accurate | 1.91 s | 349 ms | 284 ms |
| **End of command** | **4 ms** | **<1 ms** | **2.05 s** | **365 ms** | **297 ms** |

We used two inference threads on the Pi and N100 and four on the i9 and Mac. The Mac ran in Docker Desktop. On the Pi 4, the optimized ARM64 models cut processing time by 8.6% to 9.7% in three Light replays. A one-second Light check took 94 ms on average, down from 101 ms.

#### Intel CPU and GPU options

On the N100, Light is the default. With Accurate, you can speed up the CPU checks or run one-second checks on the Intel GPU. We tested each option separately.

| N100 with Accurate | One-second speaker check | Recognition | Trimming |
|---|---:|---:|---:|
| CPU | 119 ms | 276 ms | 138 ms |
| CPU with `FLUSH_DENORMALS=true` | 67 ms | 135 ms | 68 ms |
| OpenVINO with `OPENVINO_VOICE=true` | 45 ms | 166 ms | 46 ms |

Recognition can involve several checks. OpenVINO runs only one-second Accurate checks on the GPU. Other lengths and Isolation still use the CPU. With Vision Match active on the same N100 GPU, the median one-second check took 83 ms. On the i9-13900H, the same check took 17.5 ms on the CPU and 15.5 ms on the Iris Xe. See [Intel GPU](docs/installation.md#intel-gpu).

#### NVIDIA GPU (CUDA)

| | RTX 3050 | RTX 4000 SFF Ada | GB10 |
|---|---|---|---|
| Speaker model | Accurate | Accurate | Accurate |
| Recognition | 20 ms | 12 ms | 12 ms |
| Trimming | 10 ms | 6 ms | 6 ms |
| Wake Word Aligner | 10 ms | <10 ms | 10 ms |
| Isolation | 101 ms | 51 ms | 50 ms |
| **End of command** | **111 ms** | **57 ms** | **56 ms** |

The earlier RTX tests used CUDA 12. The GB10 used CUDA 13 with `KEEP_GPU_MEMORY=true`. Without it, Isolation took about 80 ms on the GB10. The Wake Word Aligner always runs on the CPU.

On the GB10, keeping the speaker model's GPU buffers for longer windows saved 20% to 25% per Accurate check and 19% to 31% per Light check. Both builds used `KEEP_GPU_MEMORY=true`. The previous build already kept the one-second buffers.

| GB10 speaker check | 2026.12.4 | With buffer reuse |
|---|---:|---:|
| Accurate, 1.5 seconds | 8.02 ms | 6.39 ms |
| Accurate, 4 seconds | 14.26 ms | 10.66 ms |
| Light, 1.5 seconds | 6.21 ms | 5.03 ms |
| Light, 4 seconds | 9.00 ms | 6.20 ms |

Across 20 paired replays, median processing time for an isolated follow-up fell from 74.6 ms to 65.2 ms. The cleaned audio matched byte for byte. Total processing time for the two-turn conversation varied with CPU scheduling.

#### GPU Memory

These measurements used Accurate on the RTX 4000 SFF Ada and GB10 with `KEEP_GPU_MEMORY` off.

| | amd64 image (CUDA 12) | arm64 image (CUDA 13) |
|---|---|---|
| Kept, Recognition and Trimming | 0.6 GB | 0.7 GB |
| Kept, with Isolation | 0.8 GB | 0.9 GB |
| Most during a command | 0.9 GB | 0.9 GB |
| Most during a command, with Isolation | 1.6 GB | 1.7 GB |

With `KEEP_GPU_MEMORY=true`, the extra speaker buffers used about 77 MiB on the GB10. Isolation kept about 0.75 GB more between commands. See [GPU Memory](docs/installation.md#gpu-memory).

#### How It Is Measured

We replayed a five-second command with TV audio before and after it, using 80 ms chunks. The times include any backlog that would build up as audio arrives. The speaker check tables measure individual model calls. All times exclude model loading.

- **Recognition** measures the processing time to identify the speaker from the command when the wake word is too short to identify them. A clear wake word can identify the speaker before the command starts.
- **Trimming** is the time to decide the command is over once the user stops. The command ends there no matter what the TV is doing.
- **Wake Word Aligner** is the time to find where the wake word ends. It runs once about a second into the command while the command's first audio is still held for the voice check. It adds nothing at the end of the command.
- **Isolation** runs once the command ends. On a CPU it uses a version of the model made for the CPU (LSTMs in 8 bits). That version is twice as fast and gives nearly identical results.
- **End of command** is the sum of the Trimming and Isolation times before rounding. It excludes the wait for enough audio to decide that speech has ended.
- On a Pi 4, use Light. A one-second Accurate check took about 300 ms, longer than the 200 ms between checks.

The Accurate model makes the fewest mix-ups between people and with TV voices. The Light model uses about a third of the CPU. With Light, a TV voice cutting in ends the command about a second later. Ground Control picks Accurate on an NVIDIA GPU, an Apple M-series chip or an x86 CPU with more than 4 cores. It picks Light on other ARM CPUs and smaller x86 CPUs like the N100. You can change it under **Settings > Voice Match** without re-enrolling anyone.

On amd64, the CUDA image works with NVIDIA GPUs from the GTX 10 series (Pascal) to the RTX 50 series (Blackwell). On arm64, it works with the GB10 and other Blackwell boards. It needs 1 GB of free GPU memory or 2 GB with Isolation. Vision Match needs about 0.5 GB more.

</details>
<p></p>
<details>
<summary><strong>Vision Match</strong></summary>
<p></p>

These tables show how long Ground Control takes for one camera look.

#### CPU

| | Raspberry Pi 4 | Intel N100 | i9-13900H | MacBook Pro (M5 Pro) |
|---|---|---|---|---|
| Vision models | Light | Light, Accurate recognition | Light, Accurate recognition | Light, Accurate recognition |
| Face Detection | 361 ms | 80 ms | 18 ms | 18 ms |
| Hand Gestures | 455 ms | 94 ms | 23 ms | 20 ms |
| Face Recognition | 78 ms | 173 ms | 35 ms | 49 ms |
| **All features** | **671 ms** | **292 ms** | **64 ms** | **70 ms** |
| Looks a second | 1.5 | 3.4 | 15.6 | 14.4 |

These numbers use the CPU image with Ground Control's default threads. That is 2 threads on the Pi and the N100 and 4 on the others. The MacBook Pro runs it in Docker Desktop. Each column uses that machine's default models. Accurate Hand Gestures is too slow on a CPU: 1.8 s a look on the N100, 352 ms on the i9 and 256 ms on the MacBook Pro.

#### NVIDIA GPU (CUDA)

| | RTX 3050 | RTX 4000 SFF Ada | GB10 |
|---|---|---|---|
| Vision models | Accurate | Accurate | Accurate |
| Face Detection | 9 ms | 6 ms | 8 ms |
| Hand Gestures | 23 ms | 12 ms | 13 ms |
| Face Recognition | 5 ms | 3 ms | 5 ms |
| **All features** | **34 ms** | **17 ms** | **17 ms** |
| Looks a second | 29.1 | 58.7 | 58.7 |

These numbers use the CUDA image with CUDA 12 on the RTX 3050 and the RTX 4000 and CUDA 13 on the GB10. The vision models' time depends on the GPU's compute, so a GPU with about half the compute takes about twice as long for them. Reading the JPEG and the rest of a look's work run on the machine's CPU even in the CUDA image, so that part doesn't change with the GPU. `KEEP_GPU_MEMORY` is on for the RTX 4000 and the GB10. It keeps the vision models' GPU memory between looks (see [GPU Memory](docs/installation.md#gpu-memory)). Without it, a look with every feature takes 21 ms on the RTX 4000 and 31 ms on the GB10.

#### Intel GPU (OpenVINO)

| | Intel N100 | i9-13900H |
|---|---|---|
| GPU | UHD Graphics | Iris Xe |
| Vision models | Light, Accurate recognition | Light, Accurate recognition |
| Face Detection | 29 ms | 10 ms |
| Hand Gestures | 26 ms | 9 ms |
| Face Recognition | 37 ms | 10 ms |
| **All features** | **81 ms** | **25 ms** |
| Looks a second | 12.4 | 40.4 |

These numbers use the OpenVINO image, which runs the vision models on the machine's Intel GPU. The models are the same defaults as on the CPU. With every model on Accurate, a look takes 409 ms on the N100 and 102 ms on the Iris Xe. Most of that is Accurate Hand Gestures, at 314 ms and 75 ms. Voice Match uses the CPU by default. Set `OPENVINO_VOICE=true` to run one-second Accurate speaker checks on the Intel GPU. See [Intel GPU](docs/installation.md#intel-gpu).

#### GPU Memory

This table shows how much GPU memory the CUDA image uses with every vision model on Accurate. It was measured on the RTX 4000 SFF Ada and the GB10.

| | amd64 image (CUDA 12) | arm64 image (CUDA 13) |
|---|---|---|
| Kept | 0.4 GB | 0.4 GB |
| Most during a look | 0.5 GB | 0.6 GB |
| Kept with `KEEP_GPU_MEMORY` | 0.7 GB | 0.7 GB |

The vision models load when the first kiosk asks for a look. Each model hands the memory of a run back when the run is done, so a look needs more for a moment than what is kept. With `KEEP_GPU_MEMORY` on, the models keep that memory and a look adds nothing to it. If some kiosks send frames of another shape, such as a kiosk in portrait, each shape adds about 0.05 GB and its looks use up to 0.15 GB more while they run. Vision Match shares the CUDA runtime with Voice Match. Together they keep about 0.25 GB more than Voice Match's numbers above, or 0.5 GB more with `KEEP_GPU_MEMORY`.

#### How It Is Measured

Each test sends 64 frames from an Echo Show 5's camera through Ground Control's own code just like a kiosk does. They are 640x480 JPEGs, the size Kiosk Satellite sends, and each one has a face looking at the camera and a raised hand. Each row is timed in a run of its own after half a minute of looks, so the machine is at the speed it keeps up.

- **Face Detection** is a look for faces alone. **Hand Gestures** is a look for hands alone. Both include reading the JPEG.
- **Face Recognition** is the time to recognize one face once it is found. Once someone is recognized, their face is checked again only every 2 seconds. A face not named yet is checked on every look for its first 2 seconds and once a second after that.
- **All features** is one look with Face Detection, Face Recognition and Hand Gestures. That is the longest a look takes. Hand Gestures runs at the same time as the other two in that look, so it takes less than the three rows added up.
- **Looks a second** is how many of those looks Ground Control keeps up with. A kiosk sends one frame at a time and only after something moves, so several kiosks can share them. Since Face Recognition runs on at most one look a second, the looks between get closer to the time of Face Detection and Hand Gestures alone.
- On a Pi 4, Face Detection dismisses the screensaver about a second after a face looks at the kiosk. Hand Gestures feel slow there because a gesture needs more than one look.

Each feature has its own model under **Settings > Vision Match**:

- **Face Detection:** both models found every face looking at the kiosk on the test set and let the same turned heads through. Accurate takes about 3 times as long, so Light is the default on a CPU.
- **Hand Gestures:** Accurate gets the finger count right more often at 3 m and in dim light, 96% of frames compared to 68%. It runs on every look, so Light is the default on a CPU.
- **Face Recognition:** Accurate recognizes small faces in dim light more often, 93% compared to 71%. After a face's first 2 seconds in view it runs at most once a second, so Accurate is the default on x86 CPUs and Apple M-series chips. A Raspberry Pi and other ARM CPUs use Light.

On an NVIDIA GPU every feature uses Accurate. Changing the Face Recognition model doesn't require enrolling any faces again.

</details>

## Install

Ground Control runs as a Home Assistant app or as a standalone Docker container. See [Installation](docs/installation.md) for the details and every option.

### Home Assistant App

The simplest way to run Ground Control is as a Home Assistant app. It runs on the CPU of the machine running Home Assistant.

[![Open your Home Assistant instance and show the add app repository dialog with a specific repository URL pre-filled.](https://my.home-assistant.io/badges/supervisor_add_addon_repository.svg)](https://my.home-assistant.io/redirect/supervisor_add_addon_repository/?repository_url=https%3A%2F%2Fgithub.com%2Fjxlarrea%2Fkiosk-satellite-ground-control)

1. Select the button above or add `https://github.com/jxlarrea/kiosk-satellite-ground-control` under **Settings > Apps > App store > Repositories**.
2. Install **Kiosk Satellite Ground Control** and start it.
3. Open **Ground Control** in the sidebar.

The app needs Home Assistant OS or a Supervised install. For Isolation on an NVIDIA GPU, run the Docker container on a machine with the GPU instead.

### Standalone Docker Container

Use the Docker container to run Ground Control on a machine other than Home Assistant's, on an NVIDIA GPU, on an Intel GPU or on an AMD GPU. There is an image for each:

| Image | Tag | Runs |
|---|---|---|
| CPU | `latest` | Everything on the CPU of an amd64 or arm64 machine. |
| NVIDIA GPU (CUDA) | `cuda` | Everything on an NVIDIA GPU. |
| Intel GPU (OpenVINO) | `openvino` | Vision Match on an Intel GPU. Optional GPU acceleration for Accurate voice checks. |
| AMD GPU (Vulkan) | `vulkan` | Each model on an AMD GPU when it is faster there than on the CPU. |

In every command below, `HA_URL` is your Home Assistant address. Kiosks sign in with the Home Assistant token they already have and Ground Control checks that token against Home Assistant. You also log in through `HA_URL` in your browser, so use an address your browser can open. Avoid one that only works inside Docker.

To skip the login, set `HA_TOKEN` to a long-lived access token from your Home Assistant profile. Anyone who can reach port 10900 can then open Ground Control without logging in. See [Skip the Login](docs/installation.md#skip-the-login).

The commands publish port 10900 with `-p 10900:10900`. That way the service isn't discovered automatically, so enter this machine's address in each kiosk. See [Installation](docs/installation.md#docker) for the host network and for every setting.

#### Docker Compose

Use [compose.yaml](compose.yaml) for the CPU, [compose.cuda.yaml](compose.cuda.yaml) for an NVIDIA GPU, [compose.openvino.yaml](compose.openvino.yaml) for an Intel GPU or [compose.vulkan.yaml](compose.vulkan.yaml) for an AMD GPU. Set `HA_URL` in the file, then run `docker compose up -d`. For a GPU, name the file, as in `docker compose -f compose.cuda.yaml up -d`. All four use the host network, so the service is discovered automatically on the same network.

#### CPU

```bash
docker run -d --name ground-control -p 10900:10900 \
  -e HA_URL=http://homeassistant.local:8123 \
  -v ground-control:/data ghcr.io/jxlarrea/kiosk-satellite-ground-control
```

#### NVIDIA GPU (CUDA)

```bash
docker run -d --name ground-control --gpus all -p 10900:10900 \
  -e HA_URL=http://homeassistant.local:8123 \
  -v ground-control:/data ghcr.io/jxlarrea/kiosk-satellite-ground-control:cuda
```

The GPU needs to be from the GTX 10 series or newer. The host needs an NVIDIA driver from the 570 series or newer (580 or newer on arm64) and the [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html). See [NVIDIA GPU](docs/installation.md#nvidia-gpu).

If Docker runs inside an LXC container (Proxmox), set `nvidia-ctk config --set nvidia-container-cli.no-cgroups --in-place` and also pass the devices. Otherwise `nvidia-smi` fails with "Failed to initialize NVML: Unknown Error":

```bash
  --device /dev/nvidia0 --device /dev/nvidiactl --device /dev/nvidia-uvm --device /dev/nvidia-uvm-tools
```

#### Intel GPU (OpenVINO)

```bash
docker run -d --name ground-control --device /dev/dri -p 10900:10900 \
  -e HA_URL=http://homeassistant.local:8123 \
  -v ground-control:/data ghcr.io/jxlarrea/kiosk-satellite-ground-control:openvino
```

The GPU can be integrated or an Arc card, from the 11th generation of Core processors or newer. That includes the Intel N100. See [Intel GPU](docs/installation.md#intel-gpu).

#### AMD GPU (Vulkan)

```bash
docker run -d --name ground-control --device /dev/dri -p 10900:10900 \
  -e HA_URL=http://homeassistant.local:8123 \
  -v ground-control:/data ghcr.io/jxlarrea/kiosk-satellite-ground-control:vulkan
```

The speaker models, Isolation and Vision Match run on the GPU through Vulkan. Ground Control times each model on the GPU and on the CPU when it loads and runs it where it is faster. The host needs to run Linux. See [AMD GPU](docs/installation.md#amd-gpu).

#### Mac with Apple Silicon

Run the CPU command above in Docker Desktop or OrbStack. Docker on a Mac can't use the Mac's GPU, but every feature including Isolation runs on the CPU of an M-series chip. Ground Control on a Mac isn't discovered automatically, so enter the Mac's address in each kiosk. See [Mac with Apple Silicon](docs/installation.md#mac-with-apple-silicon).

## Getting started

1. **Open Ground Control.** If you installed the Home Assistant app, it's in the sidebar. If you run the container, open port 10900 and select **Log in with Home Assistant**.
2. **Connect your kiosks.** Ground Control is discovered automatically on the same network. For a kiosk on another network, enter the address from **Settings > System** in Kiosk Satellite. Approve each new kiosk on the Overview. Ground Control only accepts kiosks running Kiosk Satellite.
3. **Enroll people.** Add each person on the People page, then enroll their voice on a kiosk of every kind they talk to.
4. **Turn on Voice Match.** In Kiosk Satellite, under **Settings > Ground Control > Voice Match**, choose who each kiosk answers and turn on **Enable Trimming** and **Enable Isolation**. Turn on Isolation in Ground Control's settings too.
5. **Turn on Vision Match.** On each kiosk with a camera, turn on **Enable Vision Match** in Kiosk Satellite under **Settings > Ground Control > Vision Match**. Face Detection, Face Recognition and Hand Gestures are on by default. Then enroll each person's face from their page on the People page.

## Documentation

- [Getting started](docs/getting-started.md): the steps from installing Ground Control to recognizing who is talking to a kiosk and who is looking at it.
- [Installation](docs/installation.md): the Home Assistant app, Docker on a CPU, an NVIDIA GPU or an Intel GPU, options and updating.
- [Kiosks](docs/kiosks.md): connecting and approving kiosks, kiosks on another network and each kiosk's page.
- [People](docs/people.md): adding people, enrollment and personal commands.
- [Voice Match](docs/voice-match.md): Recognition, Trimming, the Wake Word Aligner, Isolation and the speaker models.
- [Vision Match](docs/vision-match.md): Face Detection, Hand Gestures, Face Recognition and the vision models.
- [Backup and moving](docs/backup.md): backing up the data and moving it to another machine for the app and Docker.
- [Sessions](docs/sessions.md): what each voice command did, its audio and how to download it for an issue.
- [Settings](docs/settings.md): every setting and the template for LLM conversation agents.
- [Logs and issues](docs/logs.md): reading the log and reporting an issue.

## Thank you for your support

Thank you to everyone who supports my work through [Buy Me a Coffee](https://buymeacoffee.com/jxlarrea). I test everything on real hardware, which means buying devices to reproduce issues and check changes across different manufacturers and Android flavors. Your contributions help cover those purchases and make that testing possible.

## License and credits

Ground Control is source available and free for personal, non-commercial use under [CC BY-NC-ND 4.0](LICENSE). Commercial use and redistribution of modified builds are not permitted. Commercial use includes use in hotels, offices, other businesses and properties you rent out.

Each model's license is in `models/` in a file named after the model. ReDimNet2 by Palabra.ai and Silero VAD by the Silero Team keep their MIT licenses.

The Voice Isolator models and the Wake Word Aligner model are not under CC BY-NC-ND 4.0. They have their own licenses: the [Voice Isolator license](models/voice_isolator.LICENSE.md) and the [Wake Word Aligner license](models/wake_word_aligner.LICENSE.md). They may only be used as part of Ground Control with Kiosk Satellite. They may not be redistributed alone or with other software. They may not be converted, modified or used to train other models.

The Docker images and the Home Assistant app include [espeak-ng](https://github.com/espeak-ng/espeak-ng) (GPL 3.0). It is a separate program that Ground Control runs to get the pronunciation of a wake word.
