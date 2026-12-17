-- This level runs inside DeepMind Lab (github.com/google-deepmind/lab, GPL-2.0) and requires
-- the engine's own Lua modules; see THIRD_PARTY_NOTICES.md of this repository.
--
-- nav_maze_gen: ONE fixed generated maze per process, walls + spawn only (no goals,
-- no pickups, no bots), driven from Python by jepath/envs/dmlab/env.py.
--
-- DESIGN
--   * ONE MAZE PER PROCESS. The maze is generated from OPTS.mazeSeed -- never from
--     the `seed` argument of api:start, which is the per-reset engine seed -- and
--     only on the first api:start (guarded by api._built). Every later reset reuses
--     the compiled map, so the layout is a pure function of the OPTS values.
--   * RESET = map_restart. api:nextMap returns the compiled map name the first time
--     and '' afterwards; an empty map name makes lab.reset() a map_restart of the
--     map already in memory instead of a BSP recompile of the maze.
--   * TELEPORT = PROPERTY WRITE + RESTART. The player is spawned by
--     api:updateSpawnVars, which rewrites the (single) info_player_start to the pose
--     held in OPTS.spawnX / spawnY / spawnAngle. setting_overrides exposes every OPTS
--     key as a read-write property `params.<key>`, so Python teleports with
--     lab.write_property('params.spawnX', ...) followed by lab.reset(). The engine
--     never rejects a spawn: a pose inside a wall cell is silently accepted and
--     embeds the player (the caller validates against the layout).
--   * THE randomAngleRange GOTCHA. Without spawnVars.randomAngleRange = '0' the
--     engine draws a RANDOM yaw around spawnVars.angle on every spawn, so the pose
--     would not be reproducible. It is set to '0' (and angle to the requested yaw).
--   * Any OTHER info_player_start is dropped (updateSpawnVars returns nil): the
--     generator emits one start per room; keeping them all would spawn the player at
--     an arbitrary one.
--
-- UNITS. One maze cell is 100 engine units. 1-indexed, row 1 is the TOP line of
-- the ASCII layout (DEBUG.MAZE.LAYOUT: '*' wall, ' ' floor, 'P' spawn cell):
--   x = (col - 1) * 100 + 50,   y = (H - row) * 100 + 50
-- i.e. x grows to the right and y grows UPWARD (towards row 1), like the Doom
-- frame; yaw is CCW from +x. A wall cell (row i, col j) occupies
-- x in [(j-1)*100, j*100], y in [(H-i)*100, (H-i+1)*100].
--
-- Every key of OPTS can be overridden from Python through the Lab config dict (all
-- values are strings there), e.g. config={'mazeSeed': '7', 'textureSet': 'TRON'}.
local make_map = require 'common.make_map'
local maze_generation = require 'dmlab.system.maze_generation'
local random = require 'common.random'
local texture_sets = require 'themes.texture_sets'
local custom_observations = require 'decorators.custom_observations'
local debug_observations = require 'decorators.debug_observations'
local setting_overrides = require 'decorators.setting_overrides'

local OPTS = {
    mazeSeed = 1,
    mazeWidth = 15,
    mazeHeight = 15,
    roomCount = 4,
    roomMinSize = 3,
    roomMaxSize = 5,
    extraConnectionProbability = 0.0,
    -- How the generator is CALLED. 'default' passes none of simplify / maxVariations /
    -- hasDoors (the engine defaults apply, notably simplify = true, which fills part of
    -- the maze with solid blocks); 'unsimplified' = corridors and rooms:
    -- simplify = false (the walls) and maxVariations = 1 (the textures:
    -- ONE random floor/wall pair for all the rooms of a maze); hasDoors = false and
    -- decalFrequency = 0.1 are the engine defaults and are passed only to pin them.
    -- See jepath/envs/dmlab/scenario.py MAZE_STYLES.
    mazeStyle = 'default',
    textureSet = 'MISHMASH',
    -- Spawn pose of the next (re)start. spawnX < 0 means "not set yet": the first
    -- api:start replaces it with the centre of the FIRST 'P' cell of the layout.
    spawnX = -1,
    spawnY = -1,
    spawnAngle = 0,
    -- The level never ends on its own in practice (10 h of game time per start).
    episodeLengthSeconds = 36000,
}

local api = {}
api._built = false

function api:start(episode, seed)
  -- Per-episode flag for updateSpawnVars: runs on EVERY reset, the maze below does not.
  api._spawned = false
  if not api._built then
    random:seed(OPTS.mazeSeed)
    local mazeOpts = {
        seed = OPTS.mazeSeed,
        width = OPTS.mazeWidth,
        height = OPTS.mazeHeight,
        maxRooms = OPTS.roomCount,
        roomMinSize = OPTS.roomMinSize,
        roomMaxSize = OPTS.roomMaxSize,
        extraConnectionProbability = OPTS.extraConnectionProbability,
        spawn = 'P',
        roomSpawnCount = 1,
        object = 'O',
        roomObjectCount = 0,
    }
    local decalFrequency = nil  -- nil = the key is absent = the engine default
    if OPTS.mazeStyle == 'unsimplified' then
      mazeOpts.simplify = false
      mazeOpts.maxVariations = 1
      mazeOpts.hasDoors = false
      decalFrequency = 0.1
    elseif OPTS.mazeStyle ~= 'default' then
      error("mazeStyle must be 'default' or 'unsimplified', got '" ..
            tostring(OPTS.mazeStyle) .. "'")
    end
    local maze = maze_generation.randomMazeGeneration(mazeOpts)
    api._map = make_map.makeMap{
        mapName = 'nav_maze_gen_' .. OPTS.mazeWidth .. 'x' .. OPTS.mazeHeight ..
                  '_s' .. OPTS.mazeSeed,
        mapEntityLayer = maze:entityLayer(),
        mapVariationsLayer = maze:variationsLayer(),
        useSkybox = true,
        textureSet = texture_sets[OPTS.textureSet],
        decalFrequency = decalFrequency,
    }
    debug_observations.setMaze(maze)
    if OPTS.spawnX < 0 then
      -- default spawn: the first 'P' cell in row-major scan order
      local h, w = maze:size()
      local found = false
      for i = 1, h do
        for j = 1, w do
          if not found and maze:getEntityCell(i, j) == 'P' then
            OPTS.spawnX, OPTS.spawnY = maze:toWorldPos(i, j)
            found = true
          end
        end
      end
    end
    api._built = true
  end
end

function api:nextMap()
  local map = api._map
  api._map = ''   -- every later reset is a quick map_restart of the same map
  return map
end

function api:updateSpawnVars(spawnVars)
  if spawnVars.classname == 'info_player_start' then
    if api._spawned then return nil end   -- keep exactly ONE start
    api._spawned = true
    spawnVars.origin = string.format('%g %g 30', OPTS.spawnX, OPTS.spawnY)
    spawnVars.angle = tostring(OPTS.spawnAngle)
    spawnVars.randomAngleRange = '0'      -- without it the yaw is random
  end
  return spawnVars
end

custom_observations.decorate(api)
setting_overrides.decorate{
    api = api,
    apiParams = OPTS,
    decorateWithTimeout = true,
}
return api
