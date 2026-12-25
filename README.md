# MusicBrainz Original Titles

An experimental Music Assistant plugin for listeners whose Apple Music storefront supplies romanized or translated names for Japanese music. It uses MusicBrainz to recover original artist, album, single and track names in the imported library, on catalog pages, in playlists and during playback. Apple Music continues to handle playback.

For example, the artist **Phantom Siita** appears as **ファントムシータ**, the album **Girlhood Memories** as **少女の日の思い出**, and the single **The Mermaid's Song** as **にんぎょひめのうた**. The plugin keeps official Latin names such as Ado.

## Before installing

Tested on **Music Assistant Server 2.11.0** with Python 3.14 in Docker. The offline tests also pass on 2.10.16. The plugin uses internal server interfaces and directly updates the local library's `name` field. Back up your Music Assistant data with the server stopped before installing or upgrading. Check the mount path and compatibility again when updating the server image.

- Library changes apply only to entries mapped exclusively to Apple Music. Names that already contain kana or Han characters are kept. Search queries, ranking and result membership stay unchanged.
- Library name changes persist after disabling the plugin. Catalog-only changes disappear when you reload the page with the plugin disabled. The plugin leaves the sort and search fields alone. Matching both spellings in local search is tracked in [issue #1](https://github.com/Leto50/ma-musicbrainz-original-titles/issues/1).
- Lookups send public catalog identifiers to the MusicBrainz mirror configured by Music Assistant. For unlinked remasters, the plugin can also send the public artist and album names. Apple Music URLs are lookup keys for MusicBrainz relations. The plugin never contacts Apple itself and needs no additional credentials. It can ask Music Assistant to load a track list again, as described under [Albums opened before their release](#albums-opened-before-their-release).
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

Recreate that service with `docker compose up -d musicassistant`. In Music Assistant's provider settings, enable MusicBrainz and add **MusicBrainz Original Titles**. The first pass runs in the background. Look for `Display scan finished` in the logs. Large libraries can take time on a cold cache.

## Library updates

Music Assistant suppresses individual media events during a provider sync. The plugin uses temporary SQLite triggers on the server's library connection to collect changed IDs, including mapping and credit changes. These triggers and their temporary table are removed on unload or when the connection closes. They leave the permanent schema unchanged.

After a sync or a burst of library events, the plugin processes only those IDs and the affected artists and albums. It updates the corresponding entries in its name index, including removals. A change to a favorite or play count alone requires no metadata lookup. A full pass runs at startup and on the first batch after 24 hours to catch missed changes. If temporary tracking is unavailable, the plugin falls back to full passes.

## Where names appear

The plugin processes authenticated library, player and queue read commands through Music Assistant's shared HTTP and WebSocket command registry. It recognizes media objects in responses, including cached results and commands registered after startup. New views that return the same objects work automatically. This covers the following examples.

- Artist, album and track pages, including full discographies, popular items, versions and similar artists and tracks
- Playlists, browsing, recommendations and recently played items
- Current and next tracks, queue entries and Music Assistant player updates
- Search result labels, using only names already known locally. Typing never triggers a MusicBrainz request.

Apple artist stations such as **Phantom Siita et autres artistes** can display **ファントムシータ et autres artistes**. The plugin checks the numeric Apple station ID and a recognized French or English artist station suffix. It preserves the suffix and leaves editable playlist names alone. It never searches arbitrary text for names.

The plugin matches by media type and provider ID. When a track contains only an album name, the Apple track URL can supply the album ID if it also identifies that exact track. Old history entries may lack the information needed for a match. The plugin also checks Music Assistant's cached Apple track details for those entries.

WebSocket events reuse known names after Music Assistant has filtered the event for the connected client. Live player updates use the same display state as the initial player list. Only player and queue updates can trigger a deferred lookup. Playback continues immediately. A name can change briefly after the track starts while the plugin looks it up. External devices that read their own streaming metadata can still show the provider name.

## Catalog matching

Music Assistant fetches the complete discography from the streaming provider, including albums already in the library. The plugin localizes copies of those results and the corresponding album detail responses. Opening an artist does not import the discography or rewrite the Apple Music cache. Album IDs, versions, credits, playback URIs and list order stay intact.

The plugin first reuses Japanese library titles for matching Apple album IDs. For other releases it looks up barcodes in batches, checks official editions against their release group and artist credits, and can resolve a missing or ambiguous barcode through an exact Apple album link stored by MusicBrainz. When several Japanese titles conflict, the Apple title stays visible.

Music Assistant can mix saved tracks and Apple Music tracks on the same album page. The plugin formats the Apple rows after this merge. It also covers artist tracks, top tracks and track details. It matches ISRCs in batches and requires a unique recording within six seconds of the track duration. A track without a duration needs an ISRC that belongs to a single recording. An existing recording ID must agree. For a Japanese ISRC absent from the search index, the plugin can check linked Apple editions in batches of ten. This fallback requires one official edition, the same disc and track position, a matching duration and no ISRC on the MusicBrainz recording.

For a remaster with neither a matching ISRC nor a linked Apple edition, the plugin can cross-check two MusicBrainz listings. It requires a unique official edition with the exact album name and artist credit. A romanized listing in the same release group must identify the same recording at the same disc and track position with the exact romanized song title and a compatible duration. The official recording supplies the display name. Its version, including any remaster year, stays intact.

Artist names come from exact Apple artist IDs in the library or a single MusicBrainz credit for a solo recording. This keeps the album artist from appearing as a guest under a second spelling. The plugin leaves separate guest credits in place. It keeps official Latin titles such as **HANAGATAMI**.

The plugin reuses library names and keeps up to 8,192 recent catalog labels in memory. It applies cached labels and collects missing identifiers in one pass. Browsing never waits for MusicBrainz for more than 100 ms per response. A lookup started by the request gets that short chance to finish from Music Assistant's cache. A lookup already running for an earlier request adds no delay. Missing names keep their Apple spelling until a later view. Names found so far are kept even if the MusicBrainz mirror is too slow to finish a page.

Background workers share lookups across pages, clients, players and the library scan. MusicBrainz results are cached by ISRC, barcode, artist ID and Apple ID for a day, including across restarts, and confirmed misses for an hour. Only the 4,096 most recent results are kept. On Music Assistant 2.11, an ISRC, a barcode or an Apple Music link that you add to MusicBrainz is used within about an hour after the Music Assistant mirror and its search index receive it. Library names follow at the next full pass, about once a day. On 2.10, Music Assistant can keep the earlier answer for up to 30 days. Both versions keep the full track list of a MusicBrainz edition for 30 days. The plugin only needs one when the ISRC alone is not enough. A failed or truncated response is never recorded as a miss. It is retried after a growing delay. If a library scan could not settle every name, the first library change or sync at least 15 minutes later runs a full scan again. Playback refreshes get a reserved worker. On Music Assistant 2.11, they also run at high request priority and the library scan at low priority.

Music Assistant 2.11 has no public plugin hook for formatting these results. The plugin wraps the command registry and WebSocket event delivery in memory. It restores them on unload. Access checks, write commands and playback controls stay in Music Assistant. New media models and already flattened text may need separate support. Recheck compatibility after server upgrades.

## Albums opened before their release

Before a release, Apple Music lists tracks without a duration and marks them unavailable. Music Assistant keeps that list for up to 30 days, so the tracks stay unavailable after the release. When an album page contains such a track, the plugin asks Music Assistant to load that list from Apple Music again, at most once an hour per album. The new list replaces Music Assistant's copy, which playback also uses. Track details that Music Assistant kept from before the release are dropped as well.

The page waits up to three seconds for the new list, then shows the earlier one. The next view uses the late answer. After a failure, the page keeps the earlier list and the plugin waits a minute before trying again. Only opening an album page triggers a reload.

A reload never changes the library. If Music Assistant's **Import album tracks** option is on, the imported tracks of a saved album become playable at the next library sync after the reload.

Original titles can appear before the release, as soon as MusicBrainz has the ISRC. The duration check then follows after the release, within an hour.

## How library names are selected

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
  --entrypoint /app/venv/bin/python ghcr.io/music-assistant/server:2.11.0 \
  -B -m unittest discover -s /tests -v
```
