--[[
	Evening lights for the Lotte World Tower model.
	Put this into a Script inside the tower model (next to its parts). Nothing else is needed.

	As on the real tower the building itself stays dark. Lines of light at every storey form
	pictures (the Korean flag, hearts, blossom ...), the crown glows in one colour, the crossing
	steel under it in another, and one white line runs up each slot.

	The lights follow Lighting.ClockTime: they come on at ON and go out at OFF.
	To see them at once, set Lighting.ClockTime to 19 or ALWAYS_ON to true.
]]

local ON, OFF = 18, 6 -- hours of the day
local ALWAYS_ON = false
local DAY_MINUTES = 0 -- more than 0: the script also lets the time of day run, one full day in this many minutes
local REALISTIC = true -- sky haze, glow and reflections that suit the glass; false leaves your Lighting alone

-- the pictures, in this order; take out what you do not want, e.g. { "Taegeukgi", "Korea" } on a national holiday
local PROGRAMME = { "Taegeukgi", "Korea", "Rocord", "Blossom", "Heart", "Moon", "Santa", "Tree" }
local SHOW_SECONDS = 14 -- how long each picture stays
local REST_SECONDS = 8 -- calm light between two pictures
local ROOMS = 0.6 -- the rooms behind stay lit during a picture, a little dimmer so that it stands out; 1 = no change

-- frames per second, colour of the crown, colour of the crossing steel
local LOOK = {
	Taegeukgi = { 4, { 1, 0.04, 0.12 }, { 0.05, 0.10, 1 } },
	Korea = { 1, { 1, 0.04, 0.12 }, { 0.05, 0.10, 1 } },
	Rocord = { 1, { 0.95, 0.97, 1 }, { 0.95, 0.97, 1 } },
	Blossom = { 5, { 1, 0.45, 0.70 }, { 1, 0.75, 0.88 } },
	Heart = { 3, { 1, 0.10, 0.35 }, { 1, 0.45, 0.72 } },
	Moon = { 1.5, { 1, 0.80, 0.10 }, { 1, 0.85, 0.25 } },
	Santa = { 1, { 1, 0.10, 0.08 }, { 0.05, 0.75, 0.25 } },
	Tree = { 2, { 1, 0.75, 0.15 }, { 0.05, 0.75, 0.25 } },
}
local CALM = { 0, { 0.62, 0.58, 0.52 }, { 1, 0.95, 0.86 } }
local COLOURS = {
	white = { 0.95, 0.97, 1 },
	red = { 1, 0.05, 0.14 },
	blue = { 0.06, 0.16, 1 },
	pink = { 1, 0.55, 0.76 },
	rose = { 1, 0.16, 0.45 },
	yellow = { 1, 0.80, 0.14 },
	green = { 0.06, 0.72, 0.24 },
	skin = { 0.95, 0.60, 0.42 },
}
local LINE = { 1, 0.94, 0.80 }
local AMBER, COOL = { 1, 0.62, 0.22 }, { 0.86, 0.94, 1 }
-- the white lines in the two slots: now and then light runs along them, in turn from the foot up, from the top down and from the middle outwards
local LINE_REST = 14 -- seconds of steady light between two runs
local LINE_RUN = 4 -- how long one run takes
local STEPS = 15 -- updates per second

local Lighting = game:GetService("Lighting")
local RunService = game:GetService("RunService")
local tower = script.Parent

---------------------------------------------------------------- parts
local shows, windows, slots, steel, crown, rings, halls, beacons = {}, {}, {}, {}, {}, {}, {}, {}
local parts = {}

local function take(list, part, order)
	local p = { part = part, order = order or 0, lit = false }
	table.insert(list, p)
	table.insert(parts, p)
	return p
end

for _, d in ipairs(tower:GetDescendants()) do
	if d:IsA("BasePart") then
		local n = d.Name
		local show, frame, colour = n:match("^Show_(%a+)_(%d+)_(%a+)")
		if show then
			shows[show] = shows[show] or { frames = 0 }
			local p = take(shows[show], d, tonumber(frame))
			p.colour, p.picture = COLOURS[colour] or COLOURS.white, true
			shows[show].frames = math.max(shows[show].frames, p.order)
			d.Transparency = 1 -- pictures exist only while they are shown
		elseif n:match("^Night_Windows_") then
			local zone = tonumber(n:match("^Night_Windows_(%d)"))
			take(windows, d).colour = (zone == 1 or zone == 4) and COOL or AMBER
		elseif n:match("^Slot_Light_") then
			take(slots, d, tonumber(n:match("^Slot_Light_(%d+)")))
		elseif n:match("^Diagrid_Light_Lower") then
			take(steel, d)
		elseif n:match("^Crown_Fins") or n:match("^Diagrid_Light_Crown") then
			take(crown, d)
		elseif n:match("^Crown_Steel") or n:match("^Crown_Light") or n:match("^Diagrid_Crown") then
			take(rings, d)
		elseif n:match("^Night_Lobby") or n:match("^Canopy_Ceiling_Light") or n:match("^Canopy_Edge_Light") then
			take(halls, d)
		elseif n:match("^Beacons_") then
			take(beacons, d)
		end
	end
end
if #slots == 0 then
	warn("LotteTowerLights: no light parts found. Put this script into the tower model itself.")
end
for i, p in ipairs(windows) do
	p.delay = (i * 7) % math.max(#windows, 1) * 0.6 -- rooms light up one after another
end
local programme = {}
for _, n in ipairs(PROGRAMME) do
	if shows[n] then
		table.insert(programme, n)
	else
		warn("LotteTowerLights: there is no picture called " .. n)
	end
end

-- a lit part has to shed its surface picture, because Neon does not glow through it
local function light(p, r, g, b)
	local d = p.part
	if not p.lit then
		p.lit = true
		p.colour0, p.material0 = d.Color, d.Material
		p.surface = d:FindFirstChildOfClass("SurfaceAppearance")
		if p.surface then
			p.surface.Parent = nil
		end
		pcall(function()
			p.texture0 = d.TextureID
			d.TextureID = ""
		end)
		d.Material = Enum.Material.Neon
		if p.picture then
			d.Transparency = 0
		end
		p.r = nil
	end
	if not p.r or math.abs(p.r - r) + math.abs(p.g - g) + math.abs(p.b - b) > 0.015 then
		p.r, p.g, p.b = r, g, b
		d.Color = Color3.new(r, g, b)
	end
end

local function dark(p)
	if p.lit then
		p.lit = false
		local d = p.part
		if p.picture then
			d.Transparency = 1
		end
		d.Color, d.Material = p.colour0, p.material0
		if p.surface then
			p.surface.Parent = d
		end
		pcall(function()
			d.TextureID = p.texture0
		end)
	end
end

---------------------------------------------------------------- surroundings
if REALISTIC then
	pcall(function()
		Lighting.GlobalShadows = true
		Lighting.EnvironmentDiffuseScale = 1
		Lighting.EnvironmentSpecularScale = 1
		Lighting.Brightness = 2.6
		Lighting.ShadowSoftness = 0.15
		Lighting.GeographicLatitude = 37.5
	end)
	local function once(class, props) -- never touches an effect you already have
		if not Lighting:FindFirstChildOfClass(class) then
			local o = Instance.new(class)
			for k, v in pairs(props) do
				o[k] = v
			end
			o.Parent = Lighting
		end
	end
	once("Atmosphere", { Density = 0.30, Offset = 0.10, Color = Color3.new(0.78, 0.83, 0.90), Decay = Color3.new(0.42, 0.47, 0.56), Glare = 0.25, Haze = 1.4 })
	once("BloomEffect", { Intensity = 0.7, Size = 28, Threshold = 1.3 })
	once("SunRaysEffect", { Intensity = 0.06, Spread = 0.6 })
	once("ColorCorrectionEffect", { Contrast = 0.08, Saturation = 0.05 })
end

---------------------------------------------------------------- running
local function smooth(x)
	x = math.clamp(x, 0, 1)
	return x * x * (3 - 2 * x)
end
local function mix(a, b, k)
	return { a[1] + (b[1] - a[1]) * k, a[2] + (b[2] - a[2]) * k, a[3] + (b[3] - a[3]) * k }
end
local function all(list, c, a)
	for _, p in ipairs(list) do
		light(p, a * c[1], a * c[2], a * c[3])
	end
end

local since, wait, blink, showing = nil, 0, 0, nil -- since: seconds since the lights came on
local START = 9 -- the first picture comes this long after the lights
local TURN = SHOW_SECONDS + REST_SECONDS

local function picture(name, t) -- shows one picture, t seconds after it began; nil puts everything out
	if showing and showing ~= name then
		for _, p in ipairs(shows[showing]) do
			dark(p)
		end
	end
	showing = name
	if not name then
		return
	end
	local s = shows[name]
	local f = math.floor(t * LOOK[name][1]) % s.frames + 1
	local a = math.min(smooth(t / 1.2), smooth((SHOW_SECONDS - t) / 1.2))
	for _, p in ipairs(s) do
		if p.order == f then
			light(p, a * p.colour[1], a * p.colour[2], a * p.colour[3])
		end
	end
	for _, p in ipairs(s) do -- the old frame goes out after the new one is lit, so nothing flickers
		if p.order ~= f then
			dark(p)
		end
	end
end

-- brightness of the white line at height u (0 = foot, 1 = top); only the brightness changes, never the colour
local STEADY, LOW = 0.78, 0.10
local function lineGlow(u, s)
	if s < 6 then
		return STEADY * smooth((s - 1 - 4 * u) / 0.8) -- switching on
	end
	local turn = LINE_REST + LINE_RUN + 1
	local t = (s - 6) % turn - LINE_REST
	if t <= 0 then
		return STEADY
	elseif t < 1 then
		return STEADY + (LOW - STEADY) * smooth(t) -- first the whole line sinks
	end
	local kind = math.floor((s - 6) / turn) % 3
	local way = kind == 0 and u or kind == 1 and 1 - u or math.abs(u - 0.5) * 2 -- up, down, outwards
	local front = (t - 1) / LINE_RUN * 1.45 - way
	return LOW + (STEADY - LOW) * smooth(front / 0.15) + (1 - STEADY) * smooth(front / 0.15) * (1 - smooth((front - 0.15) / 0.30))
end

local function step(dt)
	if DAY_MINUTES > 0 then
		Lighting.ClockTime = (Lighting.ClockTime + dt * 24 / (DAY_MINUTES * 60)) % 24
	end
	local c = Lighting.ClockTime
	if not (ALWAYS_ON or c >= ON or c < OFF) then
		if since then
			since, showing = nil, nil
			for _, p in ipairs(parts) do
				dark(p)
			end
		end
		return
	end
	since = (since or 0) + dt
	blink = (blink + dt) % 2

	all(halls, AMBER, 0.9 * smooth(since / 2))
	all(beacons, COLOURS.red, 0.10 + 0.90 * math.clamp(0.5 + 2.5 * math.sin(math.pi * blink), 0, 1)) -- one second on, one second off
	for _, p in ipairs(slots) do -- the white lines on both sides of the tower
		local a = lineGlow(p.order / #slots, since)
		light(p, a * LINE[1], a * LINE[2], a * LINE[3])
	end

	local name, t
	if #programme > 0 and since >= START then
		local q = (since - START) % (TURN * #programme)
		t = q % TURN
		if t < SHOW_SECONDS then
			name = programme[math.floor(q / TURN) + 1]
		end
	end
	picture(name, t)
	local look = name and LOOK[name] or CALM
	local k = name and math.min(smooth(t / 1.5), smooth((SHOW_SECONDS - t) / 1.5)) or 0
	local glow = smooth((since - 5.5) / 1.5)
	local rooms = 1 - k * (1 - ROOMS)
	for _, p in ipairs(windows) do
		if since > p.delay then
			local a = 0.72 * rooms * smooth((since - p.delay) / 0.4)
			light(p, a * p.colour[1], a * p.colour[2], a * p.colour[3])
		end
	end
	local top = mix(CALM[2], look[2], k)
	all(crown, top, 0.95 * glow)
	all(rings, mix(top, { 1, 1, 1 }, 0.28), glow) -- the platforms inside look a little paler
	all(steel, mix(CALM[3], look[3], k), glow)
end

RunService.Heartbeat:Connect(function(dt)
	wait = wait + dt
	if wait >= 1 / STEPS then
		local d = math.min(wait, 0.5)
		wait = 0
		step(d)
	end
end)
