# Backup and Moving

Ground Control keeps all of its data in one folder. Back it up or copy it to another installation to move Ground Control to a new machine without enrolling anyone again.

## What Is in the Data Folder

| Item | What it holds |
| --- | --- |
| `people.json` | Everyone on the People page. It includes each person's color and Home Assistant links. |
| `voices/` | Each person's enrollment audio. Each person has their own folder. |
| `profiles/` | The voiceprints. There is one file per speaker model. |
| `faces/` | Each person's face pictures from their captures. Each person has their own folder. |
| `faceprints/` | The faces built from those pictures. There is one file per Face Recognition model. |
| `kiosks.json` | Every kiosk and whether it is approved. |
| `settings.json` | The settings changed in the app, such as the speaker model, the vision models, the thresholds and Isolation. |
| `sessions.db` | Saved sessions and each kiosk's look counts. You don't need to keep it because sessions expire after a few days anyway. |
| `sessions/` | The audio and frames of saved sessions. Like `sessions.db`, you don't need to keep it. |
| `backups/` | The backups made under **Settings > Backup**. |
| `openvino/` | OpenVINO image only. The models compiled for the Intel GPU. You don't need to keep it because it is built again when it is missing. |

The folder's location depends on the installation:

| Installation | Data folder |
| --- | --- |
| Home Assistant app | It is `addon_configs/…_kiosk_satellite_ground_control` in the Samba share and File editor apps and `/addon_configs/…_kiosk_satellite_ground_control` from the SSH app. The start of the name depends on where the app was installed from. |
| Docker | It is the volume mounted at `/data`. If you used `docker run` as in the README, it is named `ground-control`. Docker Compose puts the project name in front, such as `kiosk-satellite-ground-control_ground-control`. Run `docker volume ls` to find it. Use that name in the commands below. |

## Backing Up

### In the Ground Control App

Go to **Settings > Backup**. This works the same way for the Home Assistant app and Docker and nothing has to be stopped.

- **Back up every week** makes a backup every week on the day and time you choose. It is off by default. The last 4 weekly backups are kept and older ones are deleted. If Ground Control is off at that time, the backup is made when it starts again.
- **Back up now** makes one right away. Backups made this way are kept until you delete them.

Each backup is a zip that you can download from the list. It holds everything in the data folder except `sessions/`, `backups/` and `openvino/`. Sessions from a restored backup still show their details, but their audio and frames only show if the files are still in `sessions/`.

The backups are saved in the `backups/` folder of the data folder, so they are lost if that disk fails. Download one now and then to keep a copy somewhere else. Anyone with the file has everyone's voice and face recordings, so keep it somewhere private.

The sessions database is checked during every backup. If it is damaged, no backup is made and the earlier ones are kept. The Backup page shows why a backup failed. Restart Ground Control to restore the database from the newest backup.

### Home Assistant App

Home Assistant's own backups include the app's data folder:

1. Go to **Settings > System > Backups**.
2. Back up now and include **Kiosk Satellite Ground Control** among the apps. Automatic backups that include all apps cover it too.

To keep a copy outside Home Assistant, copy the app's folder from the Samba share instead.

### Docker

Stop the container, copy the volume to a file and start it again:

```bash
docker stop ground-control
docker run --rm -v ground-control:/data -v "$PWD":/backup alpine \
  tar czf /backup/ground-control.tgz -C /data .
docker start ground-control
```

If you mounted a folder at `/data` instead of a volume, stop the container and copy that folder.

## If the Sessions Database Is Damaged

`sessions.db` is checked every time Ground Control starts. If it is damaged, it is restored from the newest backup that has a good copy of it. Only the sessions saved since that backup are lost. If there is no backup, the Sessions page starts empty. People, voices, faces, kiosks and settings are in other files and stay as they are.

The Overview shows which backup was used until the next restart. The damaged file is kept in the data folder with a name that starts with `sessions.db.damaged`. You can delete it.

## Restoring a Backup by Hand

To go back to how everything was when a backup was made, unpack it into the data folder. If you didn't download it, you can find it in the `backups/` folder of the data folder.

1. **Stop Ground Control.**
2. **Delete `sessions.db`, `sessions.db-wal` and `sessions.db-shm`** from the data folder. The last two may not be there. If they are left behind, they can damage the restored database.
3. **Unpack the backup into the data folder.** Replace what is there.
4. **Start Ground Control.**

As a Home Assistant app, stop the app and do steps 2 and 3 in the app's folder with the Samba share.

With Docker, put the backup in the current folder and run:

```bash
docker stop ground-control
docker run --rm -v ground-control:/data -v "$PWD":/backup alpine sh -c \
  'cd /data && rm -f sessions.db sessions.db-wal sessions.db-shm && unzip -o /backup/BACKUP.zip'
docker start ground-control
```

Replace `BACKUP.zip` with the name of the file.

## Moving to Another Installation

The steps are the same for any old and new installation:

1. **Install Ground Control on the new machine** and start it once to create its data folder. Use the same version as the old one or newer.
2. **Stop both.** Ground Control writes to its data folder while it runs, so copy it only while stopped.
3. **Copy the old data folder's contents into the new one.** Replace what is there. Leave out `sessions.db` and `sessions/` if you don't need the old sessions.
4. **Start the new installation.** Keep the old one stopped or uninstall it so only one installation is discovered on the network.
5. **Point the kiosks at the new machine.** Kiosks that connect through automatic discovery need no changes. If you entered the address in a kiosk under **Settings > Ground Control** in Kiosk Satellite, enter the new address there.

Everyone's voice and face stay enrolled. The kiosks stay approved and keep the users they answer. People keep the same IDs, so you don't need to relink them under **Users & Roles** in Kiosk Satellite.

The new machine might use another speaker model, such as Accurate on a GPU after Light on a Raspberry Pi. In that case the voiceprints for it are rebuilt from the enrollment audio when Ground Control starts. Nobody needs to record again. A new Face Recognition model works the same way: the faces are rebuilt from the face pictures. A model or setting you changed in the app moves with `settings.json`, so check **Settings > Voice Match** and **Settings > Vision Match** on the new machine.

### From a Home Assistant App

While the app is stopped, copy the app's folder from the Samba share or the SSH app:

- **To an app on another Home Assistant:** restore a backup of the app there under **Settings > System > Backups** or copy the folder into the new app's folder.
- **To Docker:** copy the folder's contents into the new container's data folder. For the `ground-control` volume, run:

    ```bash
    docker stop ground-control
    docker run --rm -v ground-control:/data -v /path/to/the/copy:/from alpine \
      cp -a /from/. /data/
    docker start ground-control
    ```

### From Docker

Make a backup file as in [Backing Up](#docker), then:

- **To another Docker machine:** copy `ground-control.tgz` there and restore it into the volume while the container is stopped:

    ```bash
    docker stop ground-control
    docker run --rm -v ground-control:/data -v "$PWD":/backup alpine \
      tar xzf /backup/ground-control.tgz -C /data
    docker start ground-control
    ```

- **To a Home Assistant app:** stop the app, unpack `ground-control.tgz` and copy its contents into the app's folder with the Samba share. Replace what is there, then start the app.

> **Info:** The copy replaces anyone enrolled on the new installation before the move. If you linked users to newly created people on the new installation in the meantime, update their **Ground Control person** links under **Settings > Users & Roles** in Kiosk Satellite.
