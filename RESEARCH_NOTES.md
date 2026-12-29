# Research Notes: Energy-Efficient UAV Mountain Routing

The project started in August 2025, on a hike at Mount Huangshan. 

Stone steps, going up forever. Porters passing me with more than fifty kilos hanging off a bamboo pole across one shoulder. A step, a stop, a breath. Calluses right where the pole sits. Paid by weight, not much, and their knees and backs pay the rest. Basically a human body fighting gravity all day. And then, overhead, a cargo drone doing the exact same climb in a few minutes, carrying supplies up to the mountaintop hotels, carrying waste back down. It looked completely ordinary up there, like nobody else even blinked at it.

My first thought wasn't about physics or optimization at all. It was just: *those men should be the ones flying that thing.* Better pay, and off the steps.

So I started walking up to the hotel staff and the drone operators and asking questions. How far does it go on one battery? How much can it lift? What happens when it's cold, or when wind comes off the ridge? How do you pick the route?

The answer kept coming back to the same thing. Battery. Not horizontal distance, climbing. Climbing eats the battery, drives up the cost, cuts the range. And nobody really had a systematic way of planning routes around the terrain. Walking up the rest of the trail, I kept thinking about a really simple question: if there's a peak in front of you, is it cheaper in energy to go straight over it, or to go around?

I've wanted to study aerospace engineering for a long time, and I love math, so this felt like the first problem that actually belonged to both. Something physical and real, that I could still turn into equations and solve on my laptop back in my dorm.

Turning it into math wasn't clean at first. You start with a drone as a point mass in quasi-steady flight: mechanical power is gravity plus quadratic aerodynamic drag ($mg v_z + \frac{1}{2}\rho C_D A |v|^3$), divide by propeller efficiency $\eta$ for electrical power, integrate over time. Minimize that over the 3D path and total flight time, subject to staying above the ground by some clearance $h_{\min}$, staying below a legal altitude ceiling $h_{\max}$, and keeping speed within bounds.

Easy to write down. Impossible to solve in closed form, it's an optimization over a whole function. So I went with direct transcription: cut the path into $N$ nodes connected by straight segments, approximate the integral as a sum, enforce clearance and speed at every node. Suddenly it's a concrete nonlinear program: $3(N-2)+1$ variables (all the interior coordinates plus total flight time) and over a hundred inequality constraints, fed into SciPy's `SLSQP`.

Three things fought back immediately.

First, derivatives. Letting `SLSQP` guess gradients with finite differences was slow and sloppy. So I sat down and worked out the exact gradient of the objective and the exact Jacobians of every constraint by hand, then coded them in vectorized NumPy. Once those were right, a 40-node problem solved in a few seconds on my laptop.

Second, local minima. `SLSQP` only sees what's right next to it. If you hand it a straight-line initial guess between start and finish, half the time it just pushes the path straight over the top of a mountain and calls it a day, even when skirting around the side is way cheaper. I had to build a multi-start wrapper that bends the initial guess sideways by different amounts so the solver actually tries both sides of a peak before picking the best feasible route. And when I was sweeping payload mass, routes would sometimes jump abruptly from one side of a ridge to the other, so I added continuation, warm-starting each payload from the previous solution to keep the sweep inside one corridor.

Third, real terrain is messy. When I finally brought in NASA/METI ASTER GDEM data for Mount Huangshan, inspected it in QGIS, cropped it, and reprojected it into metric UTM coordinates, raw pixel noise wrecked the terrain gradients. I had to apply Gaussian smoothing and build a bilinear interpolant so the optimizer could ask for elevation and slope anywhere without choking on grid artifacts.

And then came the moment that actually made the whole project worth doing.

My first version used what felt like the most obvious physics: signed gravity power, $mg \cdot v_z$. Climbing costs energy, descending gives it back, standard potential energy. I ran a payload sweep to see how heavier cargo would bend the optimal path.

Nothing moved.

Not a little, literally nothing. The optimal path length came out identical down to the meter at every single payload mass, and total energy stepped up in perfectly equal increments.

My first reaction was frustration. Obviously a bug in my code. I went hunting through the objective function, the gradients, the parameter passing. Nothing looked broken. Eventually I stopped staring at Python and wrote out the discretized objective on paper.

And there it was.

When you sum the vertical steps $z_{k+1} - z_k$ along the path, every interior node cancels out. It's a telescoping sum. The entire gravity term collapses to a constant fixed only by the start height and the end height: $mg(z_D - z_O)/\eta$. Payload mass completely drops out of the routing decision. Under that model, the optimizer can't even *see* the payload, it just solves a shortest-path / drag problem.

The code was right. The model was wrong. And the math said exactly why. A real battery-powered multirotor doesn't recharge itself on the way down. Treating descent as free energy wasn't just a minor simplification; it made the whole problem degenerate.

I wrote that observation up carefully as Proposition 1, switched to a climb-only (non-recuperative) model, $mg \cdot \max(v_z, 0)$, pay for climbing, get nothing back for descending, and suddenly the routes responded to terrain and payload the way they were supposed to. Better yet, I kept the old recuperative model in the codebase as a test: Proposition 1 predicts an exact linear energy slope of $1.40\text{ kJ/kg}$ with zero route change, and the solver has to reproduce that number.

That changed how I think about computation and proof. The computer caught that something weird was going on. Only the proof told me what it meant. If I had just patched the symptom, I would have kept a broken model for reasons I didn't understand. A weird result deserves a proof before it gets a fix. Now, whenever I code something up, I try to derive what the output *must* be in a special case and force the program to confirm it.

Once the climb-only model was working, I built five synthetic 15 km × 15 km mountain scenarios out of Gaussian peaks, from a single central barrier to a diagonal ridge blocking the whole corridor, just to see what the physics actually does under controlled conditions. The pattern was clean: whenever a detour exists, the optimal route bends 8–15% out of its way to stay low, so climb energy stays small and drag dominates. When a ridge blocks everything, it hunts for the lowest saddle and climbs there. And the extra energy cost of carrying heavier payload depends on the unavoidable climbing along the route, not on how long the route is.

Only after all of that did I go back to Mount Huangshan with the real ASTER elevation data. Closing that loop felt good. One thing jumped right out: raising the legal altitude ceiling from 120 m to 300 m cut total energy on one Huangshan route by about 12%, even though the horizontal path length barely moved. The reason is simple once you look at the profile, at 120 m, the drone is forced to dip down into valleys to stay under the ceiling and then climb right back out; at 300 m, it just bridges the valley.

I ended up writing a 27-page paper, packaging the whole thing as a clean open-source SciPy repo (`uav-mountain-routing`) so every table and figure regenerates from scratch on a laptop. Looking back, what sticks with me is what the tool didn't do: it didn't go up a mountain and notice the problem, and when those payload-sweep numbers came back suspiciously clean, it didn't stop and ask whether the physics had quietly broken.

Sitting with the finished paper, though, what bothers me most now are all the places where it stops short.

First, my paper is a jazz chart, not a solo. It gives you a static line on a map, and nothing actually flies it. A real drone doesn't get to fly in still air at constant temperature, a gust hits off a ridge, the battery sags in the cold, and the machine has to improvise on its own. Even my optimizer escapes local minima using a multi-start heuristic I can't prove is globally optimal. And my drag model is just a single $v^3$ term with constant efficiency; no wind, no induced hover power. I genuinely don't know yet: once you put honest rotor aerodynamics and mountain wind into the model, does the optimal route actually change shape, or does it just cost more?

Second, there's the sensor problem, and this one kind of shook me. When I checked the ASTER satellite DEM against the surveyed summit of Mount Huangshan, the satellite data put the peak about 65 meters too low, and meanwhile my optimizer was enforcing a 30-meter ground clearance on top of it. Every number in the case study came through an instrument I've never touched. I can prove theorems about a model, sure, but I still don't really know what a sensor does on a bad day. A drone flying alone in the mountains doesn't just need to plan, it has to know how far to trust what it's measuring.

And last, the part I keep coming back to from that first day on the steps. The porters on Huangshan are not in the room where drone routes get designed. I wrote 27 pages of math, and there isn't a single line in them that puts a porter at the controls. Technology doesn't hand itself to the people it's supposed to help. Cost, training, rules, trust, who actually gets hired, none of that falls out of an objective function.

What this project made hard to ignore is that theory doesn't land on its own. If I had stayed at my desk, I would have solved something neat that nobody on that mountain actually needed. The only reason the math meant anything was that I walked up to real people and asked what breaks on a normal day, what's heavy, what gets in the way. The people an engineering decision lands on are almost always the ones nobody remembered to ask.

That's why I'm starting the next phase now: instead of treating drones as a standalone replacement, building an optimization framework where drones and human porters work together, jointly planning ground routes and flight paths. Still early, reading, formulating, figuring out what the right model even looks like. But it feels closer to what engineering is supposed to be for me: go to the place, listen to the people who do the work now, do the math honestly, and then stay for the part after the math.
