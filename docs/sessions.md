# Sessions

Navigate to **Sessions** in the Ground Control app.

Ground Control saves two kinds of session:

- **Voice Match:** every voice command a kiosk sends: who talked, every voice check, why it ended and its audio. A conversation with follow-ups is one session with all its turns.
- **Vision Match:** each stretch of time someone is in front of a kiosk with Vision Match on: what the camera saw, what the kiosk did with it, how long each look took and a few of the frames. See [Vision Sessions](#vision-sessions).

Sessions are the place to see why a command or a gesture went the way it did.

## The Sessions List

Each row shows when the session started, the kiosk, who it was, its type, the outcome and its length. The newest are first. For a vision session, the row shows how many looks it took. Its outcome is what the kiosk did, such as a gesture and the action it ran. If the kiosk did nothing, the outcome is what was seen.

- **Type** shows only Voice Match or only Vision Match sessions.
- **Search** finds kiosks and people by name.
- **Kiosk** and **Person** narrow the list to one kiosk or one person. **Unknown voices** shows the sessions where nobody enrolled was recognized.
- **Show** narrows it to sessions that were **Cut short** or **Rejected**. Rejected includes the sessions the Wake Word Verifier stopped, which show as **False positive**.

## A Voice Session's Page

The top of the page shows the speaker, the outcome, the mode, who the kiosk answers and the speaker model. With Kiosk Satellite 2026.11.30 or later it also shows the wake word and its engine, whether an Assist pipeline or a realtime assistant answered and whether **Talk right after the wake word** was on. With Kiosk Satellite 2026.11.31 or later it shows how the turn started when it wasn't a wake word: **Ask Question**, **Start Conversation**, a follow-up or by hand. The two kinds of question reach a kiosk the same way. The kiosk tells them apart when Home Assistant's pipeline starts, so a session where it never started shows neither.

With Kiosk Satellite 2026.12.1 or later, a session also holds what happened at the kiosk while it ran: when the assistant's answer started and stopped playing, what the assistant heard and answered and why the kiosk closed the session. None of it changes what is sent to the assistant. The words the assistant heard and answered are only kept while **Keep audio** is on.

| Section | What it shows |
| --- | --- |
| Timeline | The waveform of the session colored by who was talking, the voice scores over time against the thresholds and where speech started and stopped. With Trimming, it marks the parts sent to the assistant and the other voices left out. When the kiosk says so, the stretches where the assistant's answer played are shaded. |
| Steps | Each step in order: the wake word and who said it, where the wake word ended when its end was left out, the user starting to talk, each recognition, other voices, Isolation and why the session ended. When the kiosk says so, the steps also show what the assistant heard and answered, how long after the user stopped it started on its answer, when the answer started and stopped playing and why the kiosk closed the session. **Result** sums it up with the number of checks, the CPU time and how long Isolation took. |
| Audio | The audio as heard by the kiosk's microphone, the audio sent to the assistant and the wake word. |
| Kiosk | The kind of device, its Kiosk Satellite version and how its microphone was set up: the echo canceller, noise suppression and gain. |
| Use this voice | Adds the user's speech from this session to a person. |

With Trimming on, **Sent to the assistant** plays the audio Ground Control sent back to the kiosk. New recordings include silence sent after a command and silence requested from Assist kiosks to keep the stream open. Further processing in the kiosk or Home Assistant can change what reaches speech recognition. Older recordings still omit those pauses.

### Use This Voice

Pick a person and choose **Add**. Only the user's speech is added. The other voices that were left out are not. When another voice talked, only the speech before it is added. This needs the session's audio, so it isn't available when **Keep audio** was off.

## Vision Sessions

A vision session starts with the first look that finds a face or a hand. It ends 10 seconds after the last look that found one or when the kiosk's camera stops. A stretch longer than 30 minutes continues in a new session. Looks that find nothing open no session. This covers things like a pet walking by or a light changing. These empty looks are counted on the [kiosk's page](kiosks.md#a-kiosks-page) instead, so the list doesn't fill up with empty stretches.

The top of a vision session's page shows what the kiosk did, its length, the vision models and whether they ran on the GPU or the CPU.

| Section | What it shows |
| --- | --- |
| Timeline | It has four lanes. **Kiosk** shows what the kiosk did, such as the screensaver dismissed or postponed, the face light turned on and each finger gesture with its action. **Face** marks a face looking at the kiosk or turned away. **Hand** marks a hand with its finger count. A count read by only one look is faded. This happens with a hand moving between two shapes. **Time** shows how long Ground Control took and the round trip from the kiosk. |
| Steps | Each step in order: a face seen, a face looking at the kiosk, the person recognized by Face Recognition, a hand, each new finger reading, what the kiosk did and why the session ended. A finger reading counts once two hand looks in a row give the same count. A hand that is blurred while it moves can read as any count for one look. |
| Performance | The median, 95th percentile and slowest time for reading the frame, Face Detection, Hand Gestures and Ground Control's whole look. It also shows the kiosk's time to encode each frame and the round trip from the kiosk. For each finger gesture, it shows the time from the first look that read its finger count to the kiosk running its action. This time includes the gesture's hold time. It also counts the frames dropped for a newer one and the frames that couldn't be read. |
| Frames | Up to 8 frames with the faces and the hand drawn on them: the first look, the first face looking at the kiosk, each new finger reading, the frame each gesture or screensaver dismissal acted on, the frame the face light was turned on for and the last look. |

## Downloading a Session

**Download** in the session's header saves the session as one zip you can attach to an issue:

- `as-heard.wav`: the audio as recorded by the kiosk's microphone.
- `sent-to-assistant.wav`: what was sent to the assistant.
- `wake-word.wav`: the wake word.
- `frames/`: a vision session's kept frames.
- `session.json`: the session's record with every event and score. For a vision session it has every look.
- `ground-control.txt`: Ground Control's details and its log from while the session ran.

Tokens are never included in the zip. If no audio or frames were kept, the zip has only the record and the log.

## Keeping Sessions

Sessions are kept for 7 days by default and then deleted with their audio and frames. Change it under **Settings > General > Sessions**:

| Setting | Default | What it does |
| --- | --- | --- |
| Keep sessions for | 7 days | Older sessions, their audio and their frames are deleted. Choose 1, 7, 30 or 90 days or set any number from 1 to 90 in the app's options. |
| Keep audio | on | Needed to replay a session or add it to a person. When off, sessions keep their record but no audio. |

Frames are kept under **Settings > Vision Match > Frames**:

| Setting | Default | What it does |
| --- | --- | --- |
| Keep frames | on | Keeps up to 8 frames for each vision session. When off, vision sessions keep their record but no frames. |
| Delete all frames | | Deletes every kept frame right away. The sessions stay but their frames are deleted. |

Ground Control keeps up to 2,000 voice sessions and 3,000 vision sessions, so a busy week in front of the kiosks never pushes voice sessions out.

**Delete session** in a session's header deletes it with its audio or frames right away.
