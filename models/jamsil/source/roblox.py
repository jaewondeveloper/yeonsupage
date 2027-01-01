"""The two Studio command-bar scripts, with positions and collision boxes worked out from the same data."""
import math, os
from lib import *
from ground import SIDE, WATER, foot_bridges
import buildings

CELL = 5.0

def _rects(mask):
    """greedy cover of the true cells by rectangles (i0, j0, i1, j1)"""
    m = mask.copy()
    H, W = m.shape
    out = []
    for i in range(H):
        j = 0
        while j < W:
            if not m[i, j]:
                j += 1
                continue
            j1 = j
            while j1 < W and m[i, j1]:
                j1 += 1
            i1 = i+1
            while i1 < H and m[i1, j:j1].all():
                i1 += 1
            m[i:i1, j:j1] = False
            out.append((i, j, i1, j1))
            j = j1
    return out

def collision(L, info):
    """(x, y, z centre, size x, size y, size z, yaw) in metres"""
    x0, y0, x1, y1 = AREA.bounds
    xs = np.arange(x0+CELL/2, x1, CELL)
    ys = np.arange(y0+CELL/2, y1, CELL)
    X, Y = np.meshgrid(xs, ys)
    bridge = clean_union([i.g for i in foot_bridges(L['road'])])
    inside = lambda g: shapely.contains_xy(g, X, Y)
    water = inside(L['water']) & ~inside(bridge.buffer(1.5))
    road = inside(L['road']) & ~water
    deck = inside(bridge.buffer(1.0)) & inside(L['water'].buffer(0.5))
    out = []
    for mask, top in ((road, 0.0), (~road & ~water & ~deck, SIDE), (deck, SIDE+0.35)):
        for i, j, i1, j1 in _rects(mask):
            ax, bx = x0+j*CELL, min(x1, x0+j1*CELL)
            ay, by = y0+i*CELL, min(y1, y0+i1*CELL)
            out.append(((ax+bx)/2, (ay+by)/2, top-0.5, bx-ax, by-ay, 1.0, 0.0))
    # a floor under everything, so nothing falls for ever
    for cx in (-250, 250):
        for cy in (-250, 250):
            out.append((cx, cy, WATER-2.0, 500, 500, 1.0, 0.0))
    def wall(a, b, z0, z1, thick):
        L_ = math.dist(a, b)
        if L_ > 0.6:
            out.append(((a[0]+b[0])/2, (a[1]+b[1])/2, (z0+z1)/2, L_, thick, z1-z0, math.atan2(b[1]-a[1], b[0]-a[0])))
    for b, kind, h, g in info:
        h = 30.0 if kind == 'world' else h
        for p in polys(b.g.simplify(1.0)):
            p = orient(p, sign=1.0)
            for ring in [p.exterior]+list(p.interiors):
                c = np.array(ring.coords)
                for a, bb in zip(c[:-1], c[1:]):
                    d = (bb-a)/max(1e-6, np.linalg.norm(bb-a))
                    n = np.array((-d[1], d[0]))*0.25          # half the thickness, inwards
                    wall(a+n, bb+n, SIDE, SIDE+h, 0.5)
    # the rail round the water
    open_ = bridge.buffer(1.5)
    for p in polys(L['water'].simplify(0.8)):
        for ring in [p.exterior]+list(p.interiors):
            c = np.array(ring.coords)
            for a, bb in zip(c[:-1], c[1:]):
                for q in lines(LineString([a, bb]).difference(open_)):
                    wall(q.coords[0], q.coords[-1], WATER-1.5, SIDE+1.2, 0.3)
    # the tower and the castle
    for x, y, sx, sy, h, yaw in ((*buildings.TOWER, 70, 70, 30, math.radians(25)), (-225, -413, 20, 20, 12, math.atan2(144, -72))):
        out.append((x, y, SIDE+h/2, sx, sy, h, yaw))
    return out

def _pack(rows, fmt, per=6):
    parts = [';'.join(fmt(r) for r in rows[i:i+per]) for i in range(0, len(rows), per)]
    return '\n'.join(p+';' for p in parts)

HEAD = '''-- %s
-- Map data (C) OpenStreetMap contributors (ODbL) and Overture Maps Foundation. Show this credit in your game.
local S = 0.28                                   -- metres in one stud
local History = game:GetService("ChangeHistoryService")
'''

SETUP = '''
local function find(name)
	for _, d in ipairs(workspace:GetDescendants()) do
		if d:IsA("BasePart") and d.Name:match("^" .. name) then return d end
	end
end
local O, X = find("Marker_O"), find("Marker_X")
assert(O and X, "Import jamsil_roblox.glb into Workspace first (Marker_O / Marker_X were not found)")
local model = O
while model.Parent ~= workspace do model = model.Parent end
assert(model:IsA("Model"), "the imported map should be one Model")
model.Name = "Jamsil"

-- right size, whatever unit was chosen at import
local want = 100 / S
local have = (X.Position - O.Position).Magnitude
if math.abs(have / want - 1) > 0.002 then model:ScaleTo(model:GetScale() * want / have) end
-- turn so that east is +X and north is -Z, road level at height 0
local dir = X.Position - O.Position
local yaw = math.atan2(-dir.Z, dir.X)
local turn = CFrame.Angles(0, -yaw, 0)
model:PivotTo(CFrame.new(0, -5 / S, 0) * turn * CFrame.new(-O.Position) * model:GetPivot())

local protos = {}
for _, d in ipairs(model:GetDescendants()) do
	if d:IsA("BasePart") then
		d.Anchored = true
		d.CanCollide = false
		d.CanTouch = false
		local kind = d.Name:match("^(.-)__")
		if kind then
			protos[kind] = protos[kind] or {}
			table.insert(protos[kind], d)
		elseif d.Name:match("^Marker_") then
			d.Transparency = 1
			d.CanQuery = false
		elseif d.Name:match("water") then
			d.CastShadow = false
		end
	end
end

-- repeated things: one model of each is kept in ServerStorage and copied into place
local store = game:GetService("ServerStorage")
local folder = model:FindFirstChild("Props") or Instance.new("Folder")
folder.Name = "Props"
folder.Parent = model
local templates = {}
for kind, parts in pairs(protos) do
	local t = Instance.new("Model")
	t.Name = kind
	for _, p in ipairs(parts) do p.Parent = t end
	local o = ORIGINS[kind]
	t.WorldPivot = CFrame.new(o[1] / S, o[3] / S, -o[2] / S)
	t.Parent = store
	templates[kind] = t
end
local SOLID = { tree_ginkgo = { 0.2, 3 }, tree_green = { 0.25, 2.6 }, tree_dark = { 0.25, 2.6 }, tree_cherry = { 0.25, 2.6 }, tree_pine = { 0.2, 2 },
	lamp = { 0.14, 4 }, signal_short = { 0.18, 5 }, signal_long = { 0.18, 5 }, signal_walk = { 0.1, 3 } }
local count = 0
for kind, x, y, z, a in SPOTS:gmatch("([%a_]+) (%S+) (%S+) (%S+) ([^;]+);") do
	local t = templates[kind]
	if t then
		local c = t:Clone()
		local cf = CFrame.new(x / S, z / S, -y / S) * CFrame.Angles(0, math.rad(a), 0)
		c:PivotTo(cf)
		local s = SOLID[kind]
		if s then
			local p = Instance.new("Part")
			p.Name = "Solid"
			p.Size = Vector3.new(s[1] * 2 / S, s[2] / S, s[1] * 2 / S)
			p.CFrame = cf * CFrame.new(0, s[2] / 2 / S, 0)
			p.Transparency = 1
			p.Anchored = true
			p.CastShadow = false
			p.Parent = c
		end
		c.Parent = folder
		count += 1
	end
end

-- the Lotte World Tower model, if it is already in Workspace
local tower = workspace:FindFirstChild("LotteWorldTower") or workspace:FindFirstChild("lotte_world_tower_roblox")
if tower and tower:IsA("Model") then
	tower.Name = "LotteWorldTower"
	local link = tower:FindFirstChild("Mall_Link_Glass", true)
	if link then
		local _, size = tower:GetBoundingBox()
		tower:ScaleTo(tower:GetScale() * (555 / S) / size.Y)
		local centre = tower:GetBoundingBox().Position
		local d = link.Position - centre
		local now = math.atan2(-d.Z, d.X)
		local base = tower:GetBoundingBox()
		local _, sz = tower:GetBoundingBox()
		local dirNow = Vector3.new(d.X, 0, d.Z).Unit
		local origin = Vector3.new(link.Position.X, base.Position.Y - sz.Y / 2, link.Position.Z) - dirNow * (39 / S)
		local want = math.rad(115)
		tower:PivotTo(CFrame.new(TOWER[1] / S, 0.15 / S, -TOWER[2] / S) * CFrame.Angles(0, want - now, 0) * CFrame.new(-origin) * tower:GetPivot())
		for _, p in ipairs(tower:GetDescendants()) do if p:IsA("BasePart") then p.Anchored = true end end
		print("Lotte World Tower placed")
	end
else
	print("No model called LotteWorldTower in Workspace: import it and run this script on a fresh copy of the map, or place it by hand")
end

workspace.StreamingEnabled = true
History:SetWaypoint("Jamsil setup")
print("Jamsil ready: " .. count .. " props placed. Now run JamsilCollision.lua")
'''

COLLIDE = '''
local old = workspace:FindFirstChild("JamsilCollision")
if old then old:Destroy() end
local folder = Instance.new("Folder")
folder.Name = "JamsilCollision"
folder.Parent = workspace
local n = 0
for x, y, z, sx, sy, sz, a in BOXES:gmatch("(%S+) (%S+) (%S+) (%S+) (%S+) (%S+) ([^;]+);") do
	local p = Instance.new("Part")
	p.Size = Vector3.new(sx / S, sz / S, sy / S)
	p.CFrame = CFrame.new(x / S, z / S, -y / S) * CFrame.Angles(0, math.rad(a), 0)
	p.Transparency = 1
	p.Anchored = true
	p.CastShadow = false
	p.CanTouch = false
	p.Parent = folder
	n += 1
end
History:SetWaypoint("Jamsil collision")
print("collision boxes: " .. n)
'''

def write(out, L, info, spots, origins):
    f = lambda v: f'{v:.1f}'
    data = 'local SPOTS = [[\n'+_pack(spots, lambda s: f'{s[0]} {f(s[1])} {f(s[2])} {s[3]:.2f} {math.degrees(s[4]):.0f}', 5)+'\n]]\n'
    orig = 'local ORIGINS = {'+', '.join(f'{k} = {{{v[0]:.0f}, {v[1]:.0f}, {v[2]:.0f}}}' for k, v in origins.items())+'}\n'
    orig += f'local TOWER = {{{buildings.TOWER[0]}, {buildings.TOWER[1]}}}\n'
    boxes = collision(L, info)
    bdata = 'local BOXES = [[\n'+_pack(boxes, lambda b: ' '.join(f'{v:.2f}' for v in b[:6])+f' {math.degrees(b[6]):.1f}', 4)+'\n]]\n'
    for name, text in (('JamsilSetup.lua', HEAD % 'Paste into the Studio command bar after importing jamsil_roblox.glb'+data+orig+SETUP),
                       ('JamsilCollision.lua', HEAD % 'Invisible collision for the map: run after JamsilSetup.lua'+bdata+COLLIDE)):
        with open(os.path.join(out, name), 'w') as fh:
            fh.write(text)
        print(name, len(text)//1000, 'kB')
    print('collision boxes', len(boxes))
