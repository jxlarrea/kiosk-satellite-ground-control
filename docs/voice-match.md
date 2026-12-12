# Voice Match

Navigate to **Settings > Voice Match** in the Ground Control app.

Voice Match is Ground Control's first set of features. It recognizes who is speaking to a kiosk and keeps only their voice in the command.

- **Recognition:** identifies who is speaking using the voiceprints of the people enrolled.
- **Trimming:** a TV or another person before, between and after the user's words is cut out of the command. The command ends when the user stops.
- **Wake Word Verifier:** checks that the wake word was really said and stops the session when the kiosk woke up to something else.
- **Wake Word Aligner:** the end of the wake word is left out of the command when the kiosk has **Talk right after the wake word** on.
- **Isolation:** other voices talking over the user's words are removed too.

Without Voice Match, a TV in the background can keep the assistant listening for many seconds after the command is over and its words end up in the command.

## On the Kiosks

Turn the features on for each kiosk in Kiosk Satellite under **Settings > Ground Control > Voice Match**:

| Kiosk setting | What it does |
| --- | --- |
| Enable Voice Match | Turns on Recognition, which identifies who is talking. |
| Answer and People | **Chosen people** makes the kiosk answer only the people picked under **People** and drop a command from anyone else. |
| Enable Trimming | Sends everything the microphone picks up to Ground Control and passes on only the user's speech. |
| Enable Wake Word Verifier | Stops the session when the kiosk woke up to something that wasn't its wake word. Needs **Use Wake Word Verifier** on in Ground Control. |
| Trust enrolled voices | A wake word in the voice of someone enrolled always passes the Wake Word Verifier. Off by default. |
| Wait for wake word verification | Plays the chime and shows the voice session only after the wake word is verified. Off by default. |
| Enable Wake Word Aligner | Leaves the end of the wake word out of the command. Needs **Use Wake Word Aligner** on in Ground Control. |
| Enable Isolation | Removes other voices under the user's words too. Needs **Use Isolation** on in Ground Control. |

The kiosk's page on the [Kiosks](kiosks.md) page shows which of these each kiosk has on. See [Voice Match](https://github.com/jxlarrea/kiosk-satellite/blob/main/docs/voice-match.md) in the Kiosk Satellite docs for every kiosk setting.

## Recognition

The user is whoever said the wake word. The kiosk sends the wake word with the command, so the voice is often recognized before the user says anything else. Otherwise it is recognized about a second into the command while the person is still talking.

A voice counts as someone enrolled when its score against their voiceprint is above the **Threshold**. Below it, the voice is unknown. A kiosk set to answer chosen people drops a command from an unknown voice or from someone not chosen.

A short command is recognized from the speech of the wake word and the command together. If that falls short of the **Threshold**, the command is scored once more as it was heard with the room around it. Only then is the voice left unknown or turned away.

A kiosk that answers chosen people turns a voice away once 2 seconds of speech have named nobody. A TV talking between the wake word and the command can fill those 2 seconds before the user says anything. When the wake word came close to one of those people, the voice is therefore only turned away at the end of the command or after 6 seconds of speech. With [Isolation](#isolation) on, a command that still names nobody is run through Isolation with that person's voiceprint and scored on what comes back. A command said over a TV often reaches the **Threshold** this way when it doesn't as the kiosk heard it.

In a conversation, a follow-up carries on with the person recognized in its first turn, so a one word answer like "yes" goes through.

### Confirmed by the Face

Turn on **Confirm voices with faces** in Kiosk Satellite under **Settings > Ground Control > Vision Match** to accept a voice under the **Threshold** as the person recognized at the kiosk by [Face Recognition](people.md#face). This only happens when both of these are true:

- That person's voiceprint is the closest to the voice. A face alone is never enough to name a voice. A voice closer to someone else's voiceprint is never taken for the person at the kiosk.
- The score reaches a line a seventh of the way from the other-voice line to the **Threshold**. This is the same line a short answer starts at. It is 0.32 with the Accurate model.

The session's page shows when a voice was accepted this way. The log shows it as `(face 0.41)` after the name. It is off by default on the kiosk. With it on, a guest who talks while someone enrolled stands at the kiosk can now and then be taken for that person.

### Short Answers

When Home Assistant asks a question (`assist_satellite.ask_question`, `assist_satellite.start_conversation`), the reply comes with no wake word to help and "yes" is too short to recognize anyone. A kiosk that answers chosen people still accepts a short reply when it sounds like one of them:

- **Up to 0.75 seconds of speech** needs a score against one of their voiceprints just over the **Other voice threshold**. That line is a seventh of the way to the **Threshold**. It is 0.32 with the Accurate model's defaults.
- **More speech needs a higher score.** The line rises to the **Threshold** at 2 seconds because a voice scores higher against its own voiceprint the more of it there is.
- **The answer is scored with the room around it.** The score uses 1.5 seconds of audio centered on the answer. One word on its own isn't enough to recognize a voice.
- **From 2 seconds on** the answer is recognized like any command.

A reply that reaches the **Threshold** this way is recognized by name like any command. A reply of a second or more often reaches it this way when its speech alone would not. Under the **Threshold**, a short answer is accepted without a name. The Speaker sensor only names who is speaking when the score reaches the **Threshold**. An answer from someone the kiosk doesn't answer is still dropped. A very short one can get through now and then. If a TV is on, turn on Isolation to keep the TV out of the answer.

#### Limits of a Short Answer

A second of speech or less is not enough to recognize a voice reliably. A short answer is a looser check than recognition and has these limits:

- **The person who answered isn't named.** Under the **Threshold** the reply is accepted without a name and the kiosk's Speaker sensor stays empty. To find out who answered in an automation, read the Speaker sensor after the reply. The sensor shows a name only when the voice reached the **Threshold**.
- **Someone else's reply can get through.** In our tests, a short reply from a voice the kiosk doesn't answer was accepted about 1 time in 50 on a kiosk that answers one person and up to 1 time in 5 on a kiosk that answers four people with similar voices. Don't count on a one word reply to keep someone out. If it matters, like when unlocking a door, ask for a reply of two seconds or more such as "yes, unlock the door". A reply that long is recognized like any command.
- **The right person's reply can still be dropped.** A quiet or mumbled "yes" can score under the line. With a TV or other people talking over the reply, about half of the short replies in our tests were dropped. Isolation cleans up the audio sent to the assistant, but the reply is accepted or dropped before Isolation runs.
- **Less than 0.2 seconds of speech is never accepted.**
- **It can't be added to a person.** Adding a session's voice to a person needs at least a second of speech.

These numbers are from the Accurate speaker model. The Light model follows the same rule with its own thresholds.

Which turns can be a short answer depends on how the kiosk reports the turn started:

| Turn | Short answer |
| --- | --- |
| A reply to something Home Assistant asked | Yes |
| A follow-up in a conversation | Yes |
| A wake word | No. A short command is recognized from the wake word and the command together. |
| A conversation started by hand, with no wake word | No |
| Kiosk Satellite before 2026.11.31, which doesn't report how the turn started | Yes, for every turn without a wake word |

Turn off **Take short answers** under **Settings > Voice Match > Recognition** to stop this. A kiosk that answers chosen people then drops a short reply to a question, as it did before Ground Control 2026.11.13.

## Trimming

With Trimming on, the kiosk sends everything its microphone picks up. Ground Control uses the voice of the person who said the wake word to decide which parts to send back.

- **Other voices are cut out.** For example, if someone speaks between "turn on the" and "kitchen lights", Trimming can remove that interruption. Some background speech can still get through, especially when voices overlap.
- **Long pauses are shortened.**
- **The command ends when the user stops talking.** This happens whatever the TV is doing and without waiting for Home Assistant's own silence detection to detect quiet.
- **The user's words on both sides of another voice are kept.** Another voice that cuts in doesn't end the command.
- **Silence follows the last word.** The command's audio ends where the user's voice ends. Some speech to text, Google Cloud's among them, needs a little audio after the last word and otherwise returns it cut short or not at all. 0.3 seconds of silence is sent after each command. It is plain silence and never the room after the word, where a TV could be talking. Turn it off with **Silence after the last word** under **Settings > Voice Match**.

The assistant gets the user's speech about a second late while they talk. That is the time it takes to tell voices apart. This doesn't delay the end of the command.

After a turn, a voice has to sound clearly like the user to start another turn in the same conversation. A TV that briefly sounds a little like them can't interrupt a realtime answer.

The **Other voice threshold** sets when someone else counts as talking. Two checks in a row under it mean another voice.

## Wake Word Verifier

A wake word engine now and then wakes a kiosk up to speech that isn't its wake word. Most often it is a voice on TV or a phrase that sounds like the wake word, like "Hey Charles" for "Hey Jarvis". The Wake Word Verifier checks that the wake word was really said. If it wasn't, the session is stopped and nothing reaches the assistant.

- **The check uses up to 0.3 seconds of audio after detection.** The wake word engine can trigger before you finish speaking. With **Talk right after the wake word** on, the microphone stream can supply the end of the word. If the stream starts after a chime, Ground Control uses the end of the wake recording and fills any missing time with silence.
- **It works with every wake word and every wake word engine.** Only the wake word's text is needed. It is pronounced in American and British English and in the kiosk's language, so a custom wake word works too. Nothing has to be made or trained for a wake word.
- **Trust enrolled voices lets a wake word in the voice of someone enrolled always pass,** however unclear it was. More wake words said over a loud TV are kept that way. A phrase that only sounds like the wake word passes too when someone enrolled says it, so it is off by default. Turn it on for a kiosk in Kiosk Satellite or on the kiosk's page under **Kiosks** in Ground Control.
- **Strictness sets how close a phrase has to sound.** It goes from Lenient to Strict in five steps under **Settings > Voice Match**. A stricter setting stops more phrases that only sound like the wake word. It also stops more real wake words said unclearly or over noise.
- **Background noise can mask one or two sounds.** For wake words with at least six sounds, Ground Control can accept less clear speech if the word stands out from the background and has a clear ending close to detection. The pronunciation must meet at least level 2 of Strictness, even at Lenient. Higher settings still apply.
- **A quiet final "s" can still count.** If the whole phrase matches closely enough for Strict, a softer final "s" can pass at any setting. This applies to the sound in "Hey Jarvis" even if you spell your wake word differently. The final sound still has to be present.
- **Quiet wake words can get a second check.** If a quiet recording narrowly misses verification and the volume drops after the word, Ground Control can check a louder copy once. The pronunciation and timing must agree with the first check. Speaker recognition still uses the original recording. This works with **Trust enrolled voices** off.
- **Timing.** One check takes about 20 ms on a fast x86 CPU, 60 ms on an Intel N100 and a quarter of a second on a Raspberry Pi 4. A second check can roughly double processing time without waiting for more audio. By default the wake sound has already played and Ground Control still holds the command's first audio for the voice check. To hold the wake sound until the check is done, see [Wait for Wake Word Verification](#wait-for-wake-word-verification).
- **If the check can't run, the session goes on** as it did before.
- **The kiosk stops listening without a sound** when a session is stopped. A Kiosk Satellite from before the Wake Word Verifier follows its **Voice not chosen** setting instead, which is quiet by default.

It doesn't stop a TV that says the wake word itself. Set the kiosk to answer **Chosen people** for that, so a voice nobody enrolled is dropped. A phrase that sounds the same as the wake word also passes, like "Alexis" for "Alexa". So does a name that starts with it, like "Alexander". Short wake words of one word have the most of those.

We replayed 357 wake words recorded on kiosks, including 103 spoken over a video. Ground Control rejected 8 at Lenient and 29 at Strict. With **Trust enrolled voices** on, it rejected 2 at Lenient. It rejected all 14 sessions where a TV triggered the wake word engine without anyone saying the wake word. Of 606 similar phrases that triggered "Hey Jarvis" with microWakeWord, 16 passed at Lenient and 4 at Strict.

It was also measured on public recordings of "Okay Nabu" from the Wake Word Collective, cut where microWakeWord woke up: 93.6% of 1,496 wake words from English speakers were kept, 94.8% of 1,578 from German speakers and 97.2% of 1,522 from French speakers. Of 934 spoken phrases that sound like "Okay Nabu" and woke a kiosk up, 112 passed. On 49 hours of German and French speech, microWakeWord woke up 60 times and none passed.

The Wake Word Verifier needs:

1. **Use Wake Word Verifier** is on in Ground Control under **Settings > Voice Match**. It is on by default.
2. **Enable Trimming** and **Enable Wake Word Verifier** on in Kiosk Satellite on each kiosk that uses it. Both are on by default.
3. A Kiosk Satellite without its own Wake Word Verifier switch is checked whenever it is on in Ground Control.

A session stopped this way shows as **False positive** on the Sessions page. Its page shows the check under **Steps**.

### Wait for Wake Word Verification

A kiosk starts the session the moment it wakes up, so a false positive still plays the wake sound and shows the voice overlay for a moment before it is stopped. With **Wait for wake word verification** on in Kiosk Satellite, the wake word goes to Ground Control first and the session starts only when it was said. A false positive then plays no sound and shows nothing on the screen.

- **It can add a small delay before the voice session starts.** The kiosk waits for the 0.3 seconds the check listens to after the wake word and then for the answer. The answer takes about 20 ms on a fast x86 CPU, 60 ms on an Intel N100 and a quarter of a second on a Raspberry Pi 4.
- **What is said during the wait is kept.** With **Talk right after the wake word** on, the command still starts right after the wake word.
- **Without an answer within 0.3 seconds the session starts** and the wake word is checked in the session instead.
- **A false positive is still saved** as a session of its own, with the wake word as the kiosk heard it.
- **A wake word that was said isn't checked again** in its session. The session's page says the kiosk waited for the check.

It is off by default. It needs a Kiosk Satellite with the **Wait for wake word verification** setting and **Enable Wake Word Verifier** on.

## Wake Word Aligner

With **Talk right after the wake word** on in Kiosk Satellite, the command's audio starts the moment the wake word is recognized. A wake word engine recognizes the word before it is over, so its end can reach the assistant in front of the command. The "xa" of "Alexa" turns "what time is it" into "So what time is it".

The Wake Word Aligner leaves that end out. It finds where the wake word ends in the wake word and the first 0.8 seconds of the command. The command then starts there:

- **It works with every wake word and every wake word engine.** Only the wake word's text is needed. It is pronounced in English and in the kiosk's language, so a custom wake word works too.
- **A command said in one breath with the wake word gets half a second of silence in front.** Speech-to-text picks up an extra word when the audio starts on a sound.
- **A command that began before the audio did gets its start back.** vsWakeWord starts the command's audio where the wake word ended. Other engines, such as microWakeWord and openWakeWord, only know that the wake word was said and start the audio a few tenths of a second after it. If the command is said in one breath it has begun by then, so "turn off the lights" reached the assistant as "off the lights". With those engines the start of the command is taken from the recording of the wake word that the kiosk sends along. The session's audio then starts with that part of the recording, and the session's page plays the wake word up to where it ended. After a pause nothing is taken from it.
- **When the end of the wake word isn't clear, nothing is left out** and the command goes on as it did before.
- **It doesn't delay the command.** It runs once while the command's first audio is still held for its voice check.

Even in the CUDA image it always runs on the CPU:

| Machine | Time per command |
| --- | --- |
| Fast x86 CPU | About 4 ms |
| MacBook Pro with an M5 Pro in Docker Desktop | About 10 ms |
| Intel N100 | About 15 ms |
| Raspberry Pi 4 | About 50 ms |

The Wake Word Aligner needs:

1. **Use Wake Word Aligner** is on in Ground Control under **Settings > Voice Match**. It is on by default.
2. **Enable Trimming**, **Talk right after the wake word** and **Enable Wake Word Aligner** on in Kiosk Satellite on each kiosk that uses it.
3. Kiosk Satellite 2026.11.30 or later.

A session's page shows where the wake word ended under **Steps**.

## Isolation

Trimming cuts other voices out between the user's words. Isolation uses the user's voiceprint to remove other voices even when they overlap. It runs on the whole turn once the user stops talking. These times cover Isolation alone for a five-second command.

| Machine | Time for Isolation |
| --- | --- |
| NVIDIA GB10 | 59 ms with `KEEP_GPU_MEMORY=true`, about 90 ms without it |
| NVIDIA RTX 4000 SFF Ada | 60 ms |
| NVIDIA RTX 3050 | 120 ms |
| AMD GPU with the [Vulkan image](installation.md#amd-gpu) | Depends on the GPU |
| Intel i9-13900H | 465 ms |
| MacBook Pro with an M5 Pro in Docker Desktop | 379 ms |
| Intel N100 | 2.55 s |
| Raspberry Pi 4 | Too slow |

For the total delay including Trimming, see [Performance Benchmarks](../README.md#performance-benchmarks). Isolation runs on the CPU even when you enable Intel GPU acceleration for speaker checks.

Isolation needs:

1. The Accurate speaker model.
2. **Use Isolation** is on in Ground Control under **Settings > Voice Match**.
3. **Enable Trimming** and **Enable Isolation** on in Kiosk Satellite on each kiosk that uses it. Turn it off on a kiosk where the short wait matters more.

Isolation works best on commands of two seconds or more. A command of about a second said over another voice is the hardest case. Some of that voice is often still there in what goes to the assistant.

If a TV is playing before your first command, Isolation can leave faint speech ahead of your words. For a recognized speaker, Ground Control mutes that stretch when there is a clear break before the command. It keeps 0.3 seconds before the first word. If a short command also fades abruptly, Ground Control tries Isolation once more with less background audio. It uses the second result only if the main speech closely matches the first pass and the ending is clearer. In six GB10 replays of one short command, the median time for Isolation went from 69 ms to 112 ms with that extra pass. You can see both changes under **Steps** in the session.

A command said right after the wake word has almost no audio in front of it, and the user's voice is told from other voices better when the room is heard before the words. A turn that starts in the first 2 seconds of the audio therefore goes to Isolation with 1.5 seconds of the room's quiet in front of it. That quiet is the quietest half second heard so far, repeated. None of it goes to the assistant. A turn later in the audio has the room before it already and goes as it is.

Isolation can reduce a short command to near silence. If the result is more than 20 dB quieter than the input, Ground Control normally sends the audio from Trimming so you don't lose the command. It can still contain other voices. Look for **Isolation not used** under **Steps** in the session.

A TV can sound enough like you to start a command right after you say the wake word. If only a brief, weak match precedes another voice and Isolation returns near silence, Ground Control checks the proposed clip without the wake word. If that check also fails, the stream stays open for your command. The session shows **Another voice left out** under **Steps**.

### Another Voice After the First Command

In a conversation, a TV or video that sounds a little like the user can pass a voice check after the first command and start a turn of its own. With Isolation on, every turn after the first is held until it ends, cleaned by Isolation and scored on what comes back:

- **The user's turn** goes to the assistant cleaned.
- **Another voice's turn** is left out. The kiosk is never told about it, so the assistant is not interrupted and answers nothing twice. The session's page shows **Another voice left out** under **Steps**.

A follow-up reaches the assistant about a second later than it would without this, since the turn is held to its end.

When Isolation returns speech, both comparisons use the same speaker check. In a two-turn replay, cleaning and scoring the follow-up took 65 ms instead of 75 ms on a GB10 and 363 ms instead of 375 ms on a MacBook Pro with an M5 Pro. These times exclude the wait for the user to finish speaking.

When the session has heard no other voice, Isolation has nothing to remove and what it returns for the user's own follow-up can score lower than the follow-up did. The turn is then taken on the higher of the two scores, so a short "okay, thank you" in a quiet room is not left out.

With Kiosk Satellite 2026.12.1 or later, the kiosk says when the assistant's answer plays. A held turn brings along the audio from just before it started, and that audio now stops where the answer ended. On a kiosk where the answer comes back through the microphone, the end of the answer no longer reaches the assistant in front of a follow-up.

In 42 recorded sessions next to a video with a voice close to the user's, 29 of 31 follow-ups reached the assistant and none of the video's speech did. Without this step, 26 follow-ups and 7 stretches of the video did.

While a turn is held for Isolation, a little silence is sent to keep the audio stream to Home Assistant open. This way speech-to-text that times out on a quiet stream, like Home Assistant Cloud's, still gets the command.

## Speaker Models

| Model | Best for | Notes |
| --- | --- | --- |
| Accurate (ReDimNet2 B3, multilingual) | An NVIDIA GPU or an x86 CPU with more than 4 cores | The fewest mix-ups between people and with TV voices. Needed for Isolation. |
| Light (ReDimNet2 B1) | A Raspberry Pi, Home Assistant Green, an Intel N100 or other small machines | About a third of the CPU. A TV voice cutting in ends the command about a second later. |

Ground Control picks Accurate on an NVIDIA GPU, an Apple M-series chip or an x86 CPU with more than 4 cores. It picks Light on other ARM CPUs and smaller x86 CPUs. Changing the model rebuilds everyone's voiceprint from the kept enrollment audio in the background, so nobody records again. Kiosks keep using the current model until the rebuild is done.

On a Pi 4, use Light. A one-second check averaged 94 ms with Light and 300 ms with Accurate. Accurate needs a check every 200 ms.

On an Intel N100, you can speed up Accurate checks with the [CPU](installation.md#cpu) or [Intel GPU](installation.md#intel-gpu) settings. Isolation still takes about 2.55 seconds for a five-second command.

## Settings

| Setting | Default | What it does |
| --- | --- | --- |
| **Recognition** | | |
| Speaker model | auto | Accurate or Light. See [Speaker Models](#speaker-models). |
| Threshold | 0.5 Accurate, 0.4 Light | How close a voice has to be to count as someone enrolled. Higher means fewer mix-ups and more unknown voices. Each model has its own. |
| Take short answers | on | Accepts a short reply like "yes" or "no" to a question from the assistant when the voice vaguely sounds like one of the people the kiosk accepts. A reply this short isn't enough to recognize who is speaking, so with this off it is ignored. Only applies to kiosks that answer chosen people. See [Short Answers](#short-answers). |
| **Trimming** | | |
| Other voice threshold | 0.29 Accurate, 0.26 Light | Two checks in a row under this score mean someone else is talking. |
| Silence after the last word | on | Sends 0.3 seconds of silence after each command. Some speech to text, such as Google Cloud's, needs it to return the last word whole. |
| **Wake Word Verifier** | | |
| Use Wake Word Verifier | on | Checks that the wake word was really said on kiosks with Trimming and the Wake Word Verifier on in Kiosk Satellite and stops the session when it wasn't. See [Wake Word Verifier](#wake-word-verifier). |
| Strictness | Lenient | How close to the wake word a phrase has to sound, from Lenient to Strict in five steps. |
| **Wake Word Aligner** | | |
| Use Wake Word Aligner | on | Leaves the end of the wake word out of the command on kiosks with Trimming and **Talk right after the wake word** on in Kiosk Satellite. See [Wake Word Aligner](#wake-word-aligner). |
| **Isolation** | | |
| Use Isolation | off | Removes other voices under the user's words on kiosks with Trimming and Isolation on in Kiosk Satellite. Needs the Accurate model. |
| Runs on | | NVIDIA GPU (CUDA), GPU (Vulkan) or CPU. The image sets which one. In the Vulkan image, each model runs on the CPU when the GPU is not faster for it. |

The thresholds are a starting point. If a TV voice is taken for someone, raise **Threshold**. If a person is often unknown, enroll them on that device model first and then lower it a little.
