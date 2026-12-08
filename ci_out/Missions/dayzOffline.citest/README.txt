SERVER MISSION FOR CI Test
Written by DownBad Atlas 1.2.

HOW TO USE IT
1. Copy this whole folder (dayzOffline.citest) into the mpmissions folder of your DayZ server.
2. In serverDZ.cfg set the mission:   template="dayzOffline.citest";
3. Start the server with the map mod loaded, for example:   -mod=@Atlas_citest
   (plus any other mods the map needs; the Play file Atlas made lists them).
4. If the mod is signed, copy the .bikey from the mod's Keys folder into the server's keys folder.

WHAT IS IN IT
- The loot economy (db folder, cfgspawnabletypes, cfgrandompresets and so on) is Bohemia's own Chernarus
  economy, unchanged. Tune it the same way as on any DayZ server.
- Written for this map by Atlas:
    cfgplayerspawnpoints.xml   70 start points in 14 groups along the shore
    cfgeventspawns.xml         26 VehicleCivilianSedan, 26 VehicleHatchback02, 26 VehicleOffroadHatchback, 26 VehicleSedan02, 26 VehicleTruck01, 26 VehicleOffroad02, 16 StaticPoliceCar, 40 StaticHeliCrash, 24 VehicleBoat
    env\zombie_territories.xml 27 infected zones, one or more at every building lot
    env\*_territories.xml      animal herds in the wild and farm animals at farms and villages
    areaflags.map              loot zones: what kind of place each part of the map is, and its tier
    mapgrouppos.xml            0 buildings that loot can spawn in
    cfgweather.xml             the standard weather with fog switched off

IMPORTANT: LOOT NEEDS BUILDINGS
Loot spawns inside buildings listed in mapgrouppos.xml. Atlas can only list buildings that are part of the map
itself. Buildings your team adds with an editor and loads through the mission are not in that list until you
export them from the game:
  1. Start the server once with everything loaded.
  2. Run the economy's building export, for example from init.c or an admin tool's script console:
        GetCEApi().ExportProxyData(vector.Zero, 100000);
  3. The game writes a new mapgrouppos.xml into the mission's storage export folder. Copy it over the one here.
Bohemia's own guide to this step: https://community.bistudio.com/wiki/DayZ:Central_Economy_setup_for_custom_terrains
Atlas has not been able to test this export itself, so follow that guide if the result looks wrong.
Until then the map has vehicles, infected, animals and crash sites, but little or no loot in buildings.

Loot tiers run from the shore (tier 1) to the deep interior (tier 4); military lots are tier 3 or higher.
Contaminated areas, trains, military convoys and seasonal events are not set up. Add positions for them to
cfgeventspawns.xml and cfgEffectArea.json if you want them.

The economy files are (c) Bohemia Interactive a.s., used under the Arma and DayZ Public License Share Alike
(ADPL-SA): https://www.bohemia.net/community/licenses/arma-and-dayz-public-license-share-alike-adpl-sa
