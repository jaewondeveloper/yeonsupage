-- CybercabDoors  (a normal Script: put it inside the imported Cybercab model)
-- Walk up to a door or the boot and press E to open or close it.
local TweenService = game:GetService("TweenService")
local car = script.Parent
local TIME = 2 -- seconds
local OPEN = { Door_R = 74.5, Door_L = 74.5, Hatch = 58 } -- degrees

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
	local glow = string.find(p.Name, "light_white") or string.find(p.Name, "light_red")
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
