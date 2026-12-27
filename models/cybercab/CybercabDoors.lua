-- CybercabDoors  (a normal Script: put it inside the imported Cybercab model)
-- Walk up to a door or the boot and press E to open or close it. Press R near the windscreen to switch the wipers on or off.
-- Press T at a seat: it leans back, or stands up again.
local TweenService = game:GetService("TweenService")
local RunService = game:GetService("RunService")
local car = script.Parent
local TIME = 2 -- seconds
local OPEN = { Door_R = 74.5, Door_L = 74.5, Hatch = 58 } -- degrees

local WIPE = 1.6 -- seconds for one wipe up and down
-- <wiper table>
local WIPERS = {
	driver = {
		degrees = 84.00,
		clip = { -0.00241, 0.35912, 0.05182 },
		blade = { -- part of the swing; blade shift in metres; blade turn
			{ 0.0000, 0.00000, 0.00000, 0.00000, 0.00000, 0.00000, 0.00000 },
			{ 0.0271, 0.00017, 0.00000, 0.00000, 0.00000, -0.00004, -0.00094 },
			{ 0.0955, 0.00053, 0.00000, 0.00000, -0.00007, -0.00161, -0.00310 },
			{ 0.2077, 0.00041, 0.00000, 0.00000, -0.00080, -0.01954, -0.00441 },
			{ 0.3455, -0.00046, 0.00000, 0.00000, -0.00226, -0.05539, -0.00286 },
			{ 0.5000, -0.00110, 0.00000, 0.00000, -0.00187, -0.04576, 0.00125 },
			{ 0.6545, -0.00125, 0.00000, 0.00000, 0.00226, 0.05529, 0.00410 },
			{ 0.7923, 0.00004, 0.00000, 0.00000, 0.00999, 0.24463, 0.00263 },
			{ 0.9045, 0.00187, 0.00000, 0.00000, 0.01698, 0.41582, -0.00197 },
			{ 0.9729, 0.00294, 0.00000, 0.00000, 0.02051, 0.50239, -0.00657 },
			{ 1.0000, 0.00336, 0.00000, 0.00000, 0.02185, 0.53526, -0.00849 },
		},
	},
	passenger = {
		degrees = 84.00,
		clip = { 0.03394, 0.85281, 0.06165 },
		blade = { -- part of the swing; blade shift in metres; blade turn
			{ 0.0000, 0.00000, 0.00000, 0.00000, 0.00000, 0.00000, 0.00000 },
			{ 0.0271, -0.00015, 0.00001, 0.00000, -0.00213, -0.01955, -0.00116 },
			{ 0.0955, -0.00052, 0.00003, 0.00000, -0.00742, -0.06806, -0.00394 },
			{ 0.2077, -0.00108, 0.00006, -0.00001, -0.01480, -0.13574, -0.00705 },
			{ 0.3455, -0.00167, 0.00009, -0.00002, -0.02079, -0.19065, -0.00872 },
			{ 0.5000, -0.00201, 0.00011, -0.00002, -0.02161, -0.19804, -0.00736 },
			{ 0.6545, -0.00215, 0.00012, -0.00002, -0.01970, -0.18048, -0.00489 },
			{ 0.7923, -0.00222, 0.00013, -0.00002, -0.01730, -0.15839, -0.00278 },
			{ 0.9045, -0.00233, 0.00013, -0.00002, -0.01551, -0.14204, -0.00130 },
			{ 0.9729, -0.00251, 0.00014, -0.00002, -0.01482, -0.13565, -0.00043 },
			{ 1.0000, -0.00258, 0.00015, -0.00002, -0.01458, -0.13339, -0.00009 },
		},
	},
}
-- </wiper table>

local parts = {}
for _, d in ipairs(car:GetDescendants()) do
	if d:IsA("BasePart") then
		d.Anchored = true
		table.insert(parts, d)
	end
end

local function starts(s, prefix)
	return string.sub(s, 1, #prefix) == prefix
end

local function find(prefix)
	for _, p in ipairs(parts) do
		if starts(p.Name, prefix) then
			return p
		end
	end
	warn("Cybercab: part not found: " .. prefix)
	return nil
end

-- glass and lights
for _, p in ipairs(parts) do
	local clear = string.find(p.Name, "glass_dark") and 0.12 or string.find(p.Name, "glass") and 0.6 or nil
	local glow = starts(p.Name, "Light_") or string.find(p.Name, "light_red") -- Light_Line_L, Light_Line_Centre, Light_Line_R, Light_Squares_L, Light_Squares_R, rear bar
	if clear or glow then
		local look = p:FindFirstChildOfClass("SurfaceAppearance")
		if look then
			look:Destroy()
		end
		pcall(function()
			p.TextureID = ""
		end)
	end
	if clear then
		p.Material = Enum.Material.Glass
		p.Color = Color3.fromRGB(28, 31, 35)
		p.Transparency = clear
		p.CastShadow = false
	elseif glow then
		p.Material = Enum.Material.Neon
		p.Color = string.find(p.Name, "red") and Color3.fromRGB(255, 30, 25) or Color3.fromRGB(235, 242, 255)
	elseif starts(p.Name, "Hinge_") then
		p.Transparency = 1
		p.CanCollide = false
	end
end

-- every opening part turns about the line between its two marker balls
local body = find("Body_paint")

-- the boot's gas struts: the cylinder stays on the car, the rod on the lid, and both keep pointing at each other
local struts = {}
for _, side in ipairs({ "L", "R" }) do
	local a, b = find("Hinge_Strut_" .. side .. "_A"), find("Hinge_Strut_" .. side .. "_B")
	local cylinder, rod = find("Strut_" .. side .. "_Cylinder"), find("Strut_" .. side .. "_Rod")
	if body and a and b and cylinder and rod then
		table.insert(struts, {
			a = body.CFrame:PointToObjectSpace(a.Position),
			b = body.CFrame:PointToObjectSpace(b.Position),
			cylinder = cylinder,
			rod = rod,
			cylinderRest = body.CFrame:ToObjectSpace(cylinder.CFrame),
			rodRest = body.CFrame:ToObjectSpace(rod.CFrame),
		})
	end
end
local function moveStruts(swing) -- swing: how the lid has moved, seen from the car
	for _, s in ipairs(struts) do
		local lid = swing:PointToWorldSpace(s.b)
		local from, to = (s.b - s.a).Unit, (lid - s.a).Unit
		local across = from:Cross(to)
		local aim = CFrame.new()
		if across.Magnitude > 1e-5 then
			aim = CFrame.fromAxisAngle(across.Unit, math.acos(math.clamp(from:Dot(to), -1, 1)))
		end
		s.cylinder.CFrame = body.CFrame * CFrame.new(s.a) * aim * CFrame.new(-s.a) * s.cylinderRest
		s.rod.CFrame = body.CFrame * CFrame.new(lid) * aim * CFrame.new(-s.b) * s.rodRest
	end
end

for name, degrees in pairs(OPEN) do
	local a, b, handle = find("Hinge_" .. name .. "_A"), find("Hinge_" .. name .. "_B"), find(name .. "_paint")
	if body and a and b and handle then
		local hinge = CFrame.new(body.CFrame:PointToObjectSpace(a.Position))
		local axis = body.CFrame:VectorToObjectSpace(b.Position - a.Position).Unit
		local moving = {}
		for _, p in ipairs(parts) do
			if starts(p.Name, name .. "_") then
				moving[p] = hinge:ToObjectSpace(body.CFrame:ToObjectSpace(p.CFrame))
			end
		end

		local amount = Instance.new("NumberValue")
		amount.Changed:Connect(function(k)
			local turned = body.CFrame * hinge * CFrame.fromAxisAngle(axis, math.rad(degrees * k))
			for p, offset in pairs(moving) do
				p.CFrame = turned * offset
			end
			if name == "Hatch" then
				moveStruts(hinge * CFrame.fromAxisAngle(axis, math.rad(degrees * k)) * hinge:Inverse())
			end
		end)

		local prompt = Instance.new("ProximityPrompt")
		prompt.ActionText = "Open"
		prompt.ObjectText = name == "Hatch" and "Boot" or "Door"
		prompt.MaxActivationDistance = 14
		prompt.RequiresLineOfSight = false
		prompt.Parent = handle
		local open = false
		prompt.Triggered:Connect(function()
			open = not open
			prompt.ActionText = open and "Close" or "Open"
			TweenService:Create(amount, TweenInfo.new(TIME, Enum.EasingStyle.Quad, Enum.EasingDirection.InOut), { Value = open and 1 or 0 }):Play()
		end)
	end
end

-- wipers: the arms turn about their shafts, the blades rock on the arms so the rubber follows the curved glass
local a0, b0, a1 = find("Hinge_Wiper_driver_A"), find("Hinge_Wiper_driver_B"), find("Hinge_Wiper_passenger_A")
local handle = find("Wiper_driver_Arm")
if body and a0 and b0 and a1 and handle then
	local function at(p)
		return body.CFrame:PointToObjectSpace(p.Position)
	end
	local scale = (at(b0) - at(a0)).Magnitude / 0.1 -- studs per metre
	local x = (at(b0) - at(a0)).Unit
	local y = at(a1) - at(a0)
	y = (y - x * y:Dot(x)).Unit
	local frame = CFrame.fromMatrix(at(a0), x, y, x:Cross(y))

	local sets = {}
	for name, w in pairs(WIPERS) do
		local a, b = find("Hinge_Wiper_" .. name .. "_A"), find("Hinge_Wiper_" .. name .. "_B")
		local arm, blade = find("Wiper_" .. name .. "_Arm"), find("Wiper_" .. name .. "_Blade")
		if a and b and arm and blade then
			table.insert(sets, {
				w = w,
				hinge = CFrame.new(at(a)),
				axis = (at(b) - at(a)).Unit,
				clip = Vector3.new(w.clip[1], w.clip[2], w.clip[3]) * scale,
				arm = arm,
				blade = blade,
				armRest = body.CFrame:ToObjectSpace(arm.CFrame),
				bladeRest = body.CFrame:ToObjectSpace(blade.CFrame),
			})
		end
	end

	local function rock(list, k)
		local i = 1
		while i < #list - 1 and k > list[i + 1][1] do
			i = i + 1
		end
		local p, q = list[i], list[i + 1]
		local t = math.clamp((k - p[1]) / (q[1] - p[1]), 0, 1)
		local v = {}
		for n = 2, 7 do
			v[n] = p[n] + (q[n] - p[n]) * t
		end
		return Vector3.new(v[2], v[3], v[4]), Vector3.new(v[5], v[6], v[7])
	end

	local function pose(k)
		for _, s in ipairs(sets) do
			local swing = body.CFrame * s.hinge * CFrame.fromAxisAngle(s.axis, math.rad(s.w.degrees * k)) * s.hinge:Inverse()
			local shift, turn = rock(s.w.blade, k)
			local spin = turn.Magnitude > 1e-5 and CFrame.fromAxisAngle(turn.Unit, turn.Magnitude) or CFrame.new()
			local rocked = frame * CFrame.new(s.clip + shift * scale) * spin * CFrame.new(-s.clip) * frame:Inverse()
			s.arm.CFrame = swing * s.armRest
			s.blade.CFrame = swing * rocked * s.bladeRest
		end
	end

	local prompt = Instance.new("ProximityPrompt")
	prompt.ObjectText = "Wipers"
	prompt.ActionText = "On"
	prompt.KeyboardKeyCode = Enum.KeyCode.R
	prompt.MaxActivationDistance = 14
	prompt.RequiresLineOfSight = false
	prompt.Parent = handle
	local on, phase = false, 0
	prompt.Triggered:Connect(function()
		on = not on
		prompt.ActionText = on and "Off" or "On"
	end)
	RunService.Heartbeat:Connect(function(dt)
		if on or phase > 0 then
			phase = phase + dt / WIPE
			if phase >= 1 then
				phase = on and phase % 1 or 0 -- switched off: finish the wipe, then park
			end
			pose(0.5 - 0.5 * math.cos(2 * math.pi * phase))
		end
	end)
end

-- seats: the backrest turns about the hip; leaning back, the whole seat also slides ahead because the boot wall is close behind
local ahead0, ahead1 = find("Hinge_Slide_A"), find("Hinge_Slide_B")
local SEAT_BACK, SEAT_SLIDE = 22, 0.28 -- degrees, metres
for _, side in ipairs({ "L", "R" }) do
	local a, b, handle = find("Hinge_Seat_" .. side .. "_A"), find("Hinge_Seat_" .. side .. "_B"), find("Seatback_" .. side .. "_leather")
	if body and a and b and handle and ahead0 and ahead1 then
		local hinge = CFrame.new(body.CFrame:PointToObjectSpace(a.Position))
		local axis = body.CFrame:VectorToObjectSpace(b.Position - a.Position).Unit
		local ahead = body.CFrame:VectorToObjectSpace(ahead1.Position - ahead0.Position) * 10 -- one metre
		local lower, upper = {}, {}
		for _, p in ipairs(parts) do
			if starts(p.Name, "Seat_" .. side .. "_") then
				lower[p] = body.CFrame:ToObjectSpace(p.CFrame)
			elseif starts(p.Name, "Seatback_" .. side .. "_") then
				upper[p] = body.CFrame:ToObjectSpace(p.CFrame)
			end
		end

		local amount = Instance.new("NumberValue") -- 0 upright, 1 leaned back
		amount.Changed:Connect(function(k)
			local slide = CFrame.new(ahead * (k * SEAT_SLIDE))
			local turn = hinge * CFrame.fromAxisAngle(axis, math.rad(-SEAT_BACK * k)) * hinge:Inverse()
			for p, rest in pairs(lower) do
				p.CFrame = body.CFrame * slide * rest
			end
			for p, rest in pairs(upper) do
				p.CFrame = body.CFrame * slide * turn * rest
			end
		end)

		local leaned = false
		local prompt = Instance.new("ProximityPrompt")
		prompt.ObjectText = "Seat"
		prompt.ActionText = "Lean back"
		prompt.KeyboardKeyCode = Enum.KeyCode.T
		prompt.MaxActivationDistance = 10
		prompt.RequiresLineOfSight = false
		prompt.Parent = handle
		prompt.Triggered:Connect(function()
			leaned = not leaned
			prompt.ActionText = leaned and "Upright" or "Lean back"
			TweenService:Create(amount, TweenInfo.new(TIME, Enum.EasingStyle.Quad, Enum.EasingDirection.InOut), { Value = leaned and 1 or 0 }):Play()
		end)
	end
end
