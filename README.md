# MusicBrainz Original Titles

An experimental Music Assistant plugin for listeners whose Apple Music storefront supplies romanized or translated names for Japanese music. It uses MusicBrainz to recover original artist, album, single and track names in the imported library. Apple Music continues to handle playback.

For example, the artist **Phantom Siita** appears as **ファントムシータ**, the album **Girlhood Memories** as **少女の日の思い出**, and the single **The Mermaid's Song** as **にんぎょひめのうた**. The plugin keeps official Latin names such as Ado.

## Before installing

Tested on **Music Assistant Server 2.10.16** with Python 3.14 in Docker. The plugin uses internal server interfaces and directly updates the local library's `name` field. Back up your Music Assistant data with the server stopped before installing or upgrading. Check the mount path and compatibility again when updating the server image.

- Only library entries mapped exclusively to Apple Music are eligible. Live catalog results and names already containing kana or Han characters are left alone.
- Display changes persist after disabling the plugin. The plugin leaves the sort and search fields alone. Matching both spellings in local search is tracked in [issue #1](https://github.com/Leto50/ma-musicbrainz-original-titles/issues/1).
- Lookups send public catalog identifiers to the MusicBrainz mirror configured by Music Assistant. Apple Music URLs are lookup keys for MusicBrainz relations. The plugin makes no requests to Apple storefronts and needs no additional credentials.
- MusicBrainz coverage varies. Missing or conflicting data can leave some names unchanged.

## Docker Compose installation

Clone this repository beside your Compose file.

```sh
git clone https://github.com/Leto50/ma-musicbrainz-original-titles.git
```

Append this read-only bind mount to the existing Music Assistant service. Keep your existing data volume and other service settings.

```yaml
services:
  musicassistant:
    volumes:
      - ./ma-musicbrainz-original-titles/musicbrainz_original_titles:/app/venv/lib/python3.14/site-packages/music_assistant/providers/musicbrainz_original_titles:ro
```

Recreate that service with `docker compose up -d musicassistant`. In Music Assistant's provider settings, enable MusicBrainz and add **MusicBrainz Original Titles**. The first pass runs in the background. Look for `Display scan finished` in the logs. Further passes run after library syncs and relevant library changes. Large libraries can take time on a cold cache.

## How names are selected

- **Artists** use an existing MusicBrainz artist ID or an unambiguous active relation to the numeric Apple artist ID. A fallback requires two distinct solo recordings with the same artist and an exact MusicBrainz alias matching the original name.
- **Albums and singles** use equivalent UPC and EAN barcode forms. All matching editions must be official and agree on the title, release group and artist IDs. The separate version field stays intact.
- **Tracks** use an ISRC and a duration within six seconds. When several recordings qualify, the disc and track position must identify the same recording across the matched editions. A conflicting recording ID prevents a rename.

The plugin checks the current name and provider mappings again before writing. It leaves favorites, artwork, provider IDs and playback associations in place.

## Disabling or removing

Disable or remove the provider in Music Assistant before removing the bind mount and recreating the service. To recover individual provider names, refresh those items while the plugin is disabled. A full backup restore also rolls back unrelated changes made since the backup.

## Offline tests

Run from the repository root with the tested server image available locally.

```sh
docker run --rm --network none \
  -v "$PWD/musicbrainz_original_titles:/app/venv/lib/python3.14/site-packages/music_assistant/providers/musicbrainz_original_titles:ro" \
  -v "$PWD/tests:/tests:ro" \
  --entrypoint /app/venv/bin/python ghcr.io/music-assistant/server:2.10.16 \
  -B -m unittest discover -s /tests -v
```
