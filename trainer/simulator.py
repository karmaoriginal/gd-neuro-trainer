#!/usr/bin/env python3
"""
Simulador mínimo que habla el mismo protocolo que el mod.

Sirve para probar el entrenador sin abrir Geometry Dash:
    python trainer/simulator.py --port 8766 &
    python trainer/train.py --port 8766 --max-episodes 5

Es un cubo con gravedad y pinchos en el suelo, nada más. No es GD real.
"""
from __future__ import annotations

import argparse
import json
import socket
import time

LEVEL_LENGTH = 6000.0
GROUND_Y = 105.0
VX = 311.0
GRAVITY = -2600.0
JUMP_VY = 620.0
SPIKES = [900.0 + 450.0 * i for i in range(11)]


def observation(x, y, vy, on_ground, holding, reward, done, event, step):
    objects = []
    for spike_x in SPIKES:
        dx = spike_x - x
        if -40 <= dx <= 700:
            objects.append([8, 2, round(dx, 1), round(GROUND_Y - y, 1), 30, 30])
    objects.sort(key=lambda o: o[2])
    return {
        "type": "obs", "step": step, "level_id": 0,
        "percent": round(100.0 * x / LEVEL_LENGTH, 3),
        "reward": round(reward, 4), "done": done, "event": event,
        "practice": True, "control": True,
        "player": {
            "x": round(x, 1), "y": round(y, 1), "vx": VX, "vy": round(vy, 1),
            "rotation": 0.0, "on_ground": on_ground, "upside_down": False,
            "dead": done and event == "death", "gravity": 1.0, "gravity_mod": 1.0,
            "speed": 1.0, "speed_mult": 1.0, "vehicle_size": 1.0,
            "dashing": False, "holding": holding,
            "ship": False, "ball": False, "ufo": False, "wave": False,
            "robot": False, "spider": False, "swing": False,
        },
        "objects": objects[:16],
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8766)
    parser.add_argument("--episodes", type=int, default=0, help="0 = hasta que el entrenador se desconecte")
    parser.add_argument("--realtime", action="store_true", help="esperar 1/60 s por paso")
    args = parser.parse_args()

    server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    server.bind(("127.0.0.1", args.port))
    server.listen(1)
    print(f"Simulador escuchando en 127.0.0.1:{args.port}")
    conn, _ = server.accept()
    stream = conn.makefile("rwb", buffering=0)

    def send(payload: dict) -> None:
        stream.write((json.dumps(payload) + "\n").encode())

    send({"type": "hello", "protocol": 1, "mod": "simulator"})
    episode = 0
    dt = 1.0 / 60.0
    try:
        while args.episodes == 0 or episode < args.episodes:
            x, y, vy = 0.0, GROUND_Y, 0.0
            on_ground, holding = True, False
            last_percent = 0.0
            step = 0
            send(observation(x, y, vy, on_ground, holding, 0.0, False, "step", step))
            while True:
                line = stream.readline()
                if not line:
                    return 0
                message = json.loads(line.decode())
                if message.get("cmd") == "reset":
                    break
                holding = int(message.get("action", 0)) == 1
                if holding and on_ground:
                    vy = JUMP_VY
                    on_ground = False
                vy += GRAVITY * dt
                x += VX * dt
                y += vy * dt
                if y <= GROUND_Y:
                    y, vy, on_ground = GROUND_Y, 0.0, True
                step += 1
                percent = 100.0 * x / LEVEL_LENGTH
                reward = 0.01 + max(0.0, percent - last_percent)
                last_percent = percent
                dead = any(abs(x - spike_x) < 18 and y < 140 for spike_x in SPIKES)
                complete = x >= LEVEL_LENGTH
                if args.realtime:
                    time.sleep(dt)
                if dead or complete:
                    event = "complete" if complete else "death"
                    reward += 50.0 if complete else -10.0
                    send(observation(x, y, vy, on_ground, holding, reward, True, event, step))
                    episode += 1
                    break
                send(observation(x, y, vy, on_ground, holding, reward, False, "step", step))
    finally:
        conn.close()
        server.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
