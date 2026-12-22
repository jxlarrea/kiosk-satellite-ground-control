# Settings

Navigate to **Settings** in the Ground Control app.

Settings has four areas. Pick one from the list on the left:

- **Voice Match:** Recognition, Trimming, the Wake Word Aligner and Isolation. See [Voice Match](voice-match.md#settings).
- **Vision Match:** the vision models, Hand sensitivity, Face Recognition and the frames kept with vision sessions. See [Vision Match](vision-match.md#settings).
- **General:** the engine, sessions, conversation agents and kiosks.
- **Backup:** weekly backups, backups on demand and downloads. See [Backup](#backup).

Changes are saved right away and take precedence over the app's options or the container's environment variables.

## General

| Setting | Default | What it does |
| --- | --- | --- |
| **Engine** | | |
| Runs on | | NVIDIA GPU (CUDA) or CPU. CUDA is available in the Docker image on a machine with an NVIDIA GPU. |
| Threads | half the CPUs, up to 4 | Threads per check. Set in the app's options or with `THREADS`. |
| **Sessions** | | |
| Keep sessions for | 7 days | Older sessions, their audio and their frames are deleted. See [Sessions](sessions.md#keeping-sessions). |
| Keep audio | on | Needed to replay a session or add it to a person. |
| **Conversation agents** | | |
| Speaker in the agent's instructions | | A template to paste into an LLM agent's instructions. See [Conversation Agents](#conversation-agents). |
| **Kiosks** | | |
| Address | | The address to enter in Kiosk Satellite for a kiosk on another network. See [Kiosks on Another Network](kiosks.md#kiosks-on-another-network). |
| **This browser** | | |
| Signed in with Home Assistant | | **Sign out** ends this browser's Home Assistant sign-in. This only shows when the web app runs on its own instead of as a Home Assistant app. |

## Backup

| Setting | Default | What it does |
| --- | --- | --- |
| **Weekly backup** | | |
| Back up every week | off | Makes a backup every week. The last 4 are kept. |
| Day and time | Sunday at 3:00 AM | When the weekly backup is made. The time zone is taken from the browser you set it in. |
| Next backup | | When the next weekly backup is made. |
| **Backups** | | |
| Back up now | | Makes a backup right away. It is kept until you delete it. |

Each backup in the list can be downloaded or deleted. See [Backup and Moving](backup.md) for what a backup holds and how to restore one.

## Conversation Agents

You can pass the speaker to an LLM conversation agent in Home Assistant so "my calendar" or "remind me" means the person talking. One template works for every kiosk:

1. In Kiosk Satellite, keep **Speaker sensor** on under **Settings > Ground Control > Voice Match**.
2. In Home Assistant, expose each kiosk's Speaker sensor to Assist under **Settings > Voice assistants > Expose**.
3. In Ground Control, open **Settings > General**, choose **Copy the template** under **Conversation agents** and paste it at the end of the agent's instructions.

The agent needs the Assist API. It reads the kiosk's Speaker sensor with GetLiveContext on each request. That way the current speaker is used even when the conversation continues from an earlier command. A name from earlier in the conversation is never reused. An empty sensor means nobody was identified.
