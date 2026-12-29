# Settings

Navigate to **Settings** in the Ground Control app.

Settings has six areas. Pick one from the tabs at the top:

- **Voice Match:** the speaker model, Trimming, the Wake Word Aligner, Isolation and the voice thresholds. See [Voice Match](voice-match.md#settings).
- **Vision Match:** the vision models, the frames kept with vision sessions, the face threshold and Hand sensitivity. See [Vision Match](vision-match.md#settings).
- **Fleet:** the fleets synced through Ground Control. See [Fleet](#fleet).
- **Backups:** Ground Control's own backups and the automatic backups of kiosks. See [Backups](#backups).
- **System:** performance, how long sessions are kept, the template for conversation agents and the theme. See [System](#system).
- **Logs:** what Ground Control has done since it started. See [Logs and Issues](logs.md).

Changes are saved right away and take precedence over the app's options or the container's environment variables. Select the question mark next to a setting to read more about it.

## Fleet

Each synced fleet has a card with its leader, its followers and whether each one is in sync. The button at the end of each kiosk's row opens its remote admin in a new tab. The menu on the card has:

| Action | What it does |
| --- | --- |
| Rename | Changes the fleet's name in Ground Control. |
| Change leader | Hands the fleet to another connected kiosk that has Settings Sync on and doesn't lead or follow another fleet. |
| Remove fleet | Deletes the fleet's saved settings, profiles and Native Dashboards from Ground Control. The settings on each kiosk are not affected. |

A fleet shows up here once a kiosk leads it with **Settings Sync** on in Kiosk Satellite under **Settings > Ground Control > Fleet Management**.

## Backups

| Setting | Default | What it does |
| --- | --- | --- |
| **Ground Control** | | |
| Back up every week | off | Makes a backup every week. The last 4 are kept. The next one is shown under the setting. |
| Day and time | Sunday at 3:00 AM | When the weekly backup is made. The time zone is taken from the browser you set it in. |
| **Kiosks** | | |
| Back up kiosks | on | Asks each kiosk with Automatic Backups on for a copy of its settings. Each kiosk's backups are on the **Backups** tab of [its page](kiosks.md#a-kiosks-page). |
| How often | every day | How often each kiosk is backed up. |
| Keep for each kiosk | 7 | How many automatic backups are kept for each kiosk. |

**Back up now** makes a Ground Control backup right away. It is kept until you delete it. Each backup in the list can be downloaded or deleted. See [Backup and Moving](backup.md) for what a backup holds and how to restore one.

## System

| Setting | Default | What it does |
| --- | --- | --- |
| **Performance** | | |
| Voices, Isolation and Vision | | What each one runs on: an NVIDIA GPU, an AMD or Intel GPU or the CPU. The number of CPU threads is set in the app's options or with `THREADS`. |
| **History** | | |
| Keep sessions for | 7 days | Older sessions, their audio and their frames are deleted. See [Sessions](sessions.md#keeping-sessions). |
| Keep audio | on | Needed to replay a session or add it to a person. |
| **Home Assistant** | | |
| Tell your assistant who is speaking | | A template to paste into an LLM agent's instructions. See [Conversation Agents](#conversation-agents). |
| Address for kiosks on other networks | | The address to enter in Kiosk Satellite. See [Kiosks on Another Network](kiosks.md#kiosks-on-another-network). |
| This browser | | **Sign out** ends this browser's Home Assistant sign-in. This only shows when the web app runs on its own instead of as a Home Assistant app. |
| **Ground Control** | | |
| Theme | Auto | Light, Dark or the same as the device. |
| Version | | The version of Ground Control. |

## Conversation Agents

You can pass the speaker to an LLM conversation agent in Home Assistant so "my calendar" or "remind me" means the person talking. One template works for every kiosk:

1. In Kiosk Satellite, keep **Speaker sensor** on under **Settings > Ground Control > Voice Match**.
2. In Home Assistant, expose each kiosk's Speaker sensor to Assist under **Settings > Voice assistants > Expose**.
3. In Ground Control, open **Settings > System**, choose **Copy** next to **Tell your assistant who is speaking** and paste it at the end of the agent's instructions.

The agent needs the Assist API. It reads the kiosk's Speaker sensor with GetLiveContext on each request. That way the current speaker is used even when the conversation continues from an earlier command. A name from earlier in the conversation is never reused. An empty sensor means nobody was identified.
