#!/usr/bin/env python3
"""
Entrenador DQN (NumPy puro) para el mod GD Neuro Trainer.

Corre en Termux, en el mismo teléfono que Geometry Dash:
    pkg install python python-numpy
    python trainer/train.py

El mod escucha en 127.0.0.1:8765 y manda una observación JSON por línea.
Este script responde {"action": 0} (soltar) o {"action": 1} (mantener salto).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import socket
import sys
import time
from collections import deque

import numpy as np

MAX_OBJECTS = 16
PLAYER_FEATURES = 21
OBJECT_FEATURES = 11
OBS_DIM = PLAYER_FEATURES + MAX_OBJECTS * OBJECT_FEATURES  # 197

HAZARD_TYPES = {2, 47}
SOLID_TYPES = {0, 21, 25, 39}
ORB_TYPES = {11, 12, 13, 29, 32, 35, 36, 37, 38, 43, 46}
PAD_TYPES = {8, 9, 10, 34, 44}
PORTAL_TYPES = {3, 4, 5, 6, 14, 15, 16, 17, 18, 19, 23, 24, 26, 27, 28, 33, 41, 42}


def clip(value: float, lo: float = -1.0, hi: float = 1.0) -> float:
    return float(min(hi, max(lo, value)))


def featurize(obs: dict) -> np.ndarray:
    """Convierte la observación JSON del mod en un vector fijo para la red."""
    p = obs.get("player", {})
    rot = math.radians(float(p.get("rotation", 0.0)))
    features = [
        clip(float(obs.get("percent", 0.0)) / 100.0, 0.0, 1.0),
        clip((float(p.get("y", 105.0)) - 105.0) / 240.0, -1.0, 1.5),
        clip(float(p.get("vy", 0.0)) / 25.0),
        clip(float(p.get("vx", 0.0)) / 20.0, 0.0, 1.5),
        math.sin(rot),
        math.cos(rot),
        1.0 if p.get("on_ground") else 0.0,
        1.0 if p.get("upside_down") else 0.0,
        1.0 if p.get("holding") else 0.0,
        1.0 if p.get("dashing") else 0.0,
        clip(float(p.get("gravity_mod", 1.0)), 0.0, 2.0),
        clip(float(p.get("speed", 1.0)) - 1.0),
        clip(float(p.get("speed_mult", 1.0)) - 1.0),
        clip(float(p.get("vehicle_size", 1.0)), 0.0, 1.5),
        1.0 if p.get("ship") else 0.0,
        1.0 if p.get("ball") else 0.0,
        1.0 if p.get("ufo") else 0.0,
        1.0 if p.get("wave") else 0.0,
        1.0 if p.get("robot") else 0.0,
        1.0 if p.get("spider") else 0.0,
        1.0 if p.get("swing") else 0.0,
    ]
    assert len(features) == PLAYER_FEATURES

    objects = list(obs.get("objects", []))[:MAX_OBJECTS]
    for i in range(MAX_OBJECTS):
        if i < len(objects):
            _obj_id, obj_type, dx, dy, w, h = objects[i]
            obj_type = int(obj_type)
            features.extend([
                1.0,
                clip(float(dx) / 700.0, -0.1, 1.0),
                clip(float(dy) / 360.0),
                clip(float(w) / 120.0, 0.0, 1.0),
                clip(float(h) / 120.0, 0.0, 1.0),
                1.0 if obj_type in HAZARD_TYPES else 0.0,
                1.0 if obj_type in SOLID_TYPES else 0.0,
                1.0 if obj_type in ORB_TYPES else 0.0,
                1.0 if obj_type in PAD_TYPES else 0.0,
                1.0 if obj_type in PORTAL_TYPES else 0.0,
                clip(obj_type / 47.0, 0.0, 1.0),
            ])
        else:
            # Objeto ausente: dx grande para que la red lo lea como "lejos".
            features.extend([0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    return np.asarray(features, dtype=np.float32)


class QNetwork:
    """MLP 197 -> 256 -> 256 -> 2 con Adam, sin frameworks."""

    def __init__(self, rng: np.random.Generator, hidden: int = 256):
        def init(fan_in: int, fan_out: int) -> np.ndarray:
            return (rng.standard_normal((fan_in, fan_out)) * math.sqrt(2.0 / fan_in)).astype(np.float32)

        self.params = {
            "W1": init(OBS_DIM, hidden), "b1": np.zeros(hidden, dtype=np.float32),
            "W2": init(hidden, hidden), "b2": np.zeros(hidden, dtype=np.float32),
            "W3": init(hidden, 2), "b3": np.zeros(2, dtype=np.float32),
        }
        self.adam_m = {k: np.zeros_like(v) for k, v in self.params.items()}
        self.adam_v = {k: np.zeros_like(v) for k, v in self.params.items()}
        self.adam_t = 0

    def forward(self, x: np.ndarray):
        p = self.params
        h1_pre = x @ p["W1"] + p["b1"]
        h1 = np.maximum(h1_pre, 0.0)
        h2_pre = h1 @ p["W2"] + p["b2"]
        h2 = np.maximum(h2_pre, 0.0)
        q = h2 @ p["W3"] + p["b3"]
        return q, (x, h1_pre, h1, h2_pre, h2)

    def q_values(self, x: np.ndarray) -> np.ndarray:
        return self.forward(x)[0]

    def train_batch(self, states, actions, targets, lr: float) -> float:
        q, (x, h1_pre, h1, h2_pre, h2) = self.forward(states)
        batch = len(actions)
        chosen = q[np.arange(batch), actions]
        error = chosen - targets
        # Huber: gradiente recortado, más estable con recompensas grandes.
        grad_chosen = np.clip(error, -1.0, 1.0) / batch
        loss = float(np.mean(np.where(np.abs(error) <= 1.0, 0.5 * error ** 2, np.abs(error) - 0.5)))

        grad_q = np.zeros_like(q)
        grad_q[np.arange(batch), actions] = grad_chosen
        p = self.params
        grads = {}
        grads["W3"] = h2.T @ grad_q
        grads["b3"] = grad_q.sum(axis=0)
        grad_h2 = (grad_q @ p["W3"].T) * (h2_pre > 0)
        grads["W2"] = h1.T @ grad_h2
        grads["b2"] = grad_h2.sum(axis=0)
        grad_h1 = (grad_h2 @ p["W2"].T) * (h1_pre > 0)
        grads["W1"] = x.T @ grad_h1
        grads["b1"] = grad_h1.sum(axis=0)

        self.adam_t += 1
        beta1, beta2, eps = 0.9, 0.999, 1e-8
        for key, grad in grads.items():
            grad = np.clip(grad, -10.0, 10.0)
            self.adam_m[key] = beta1 * self.adam_m[key] + (1 - beta1) * grad
            self.adam_v[key] = beta2 * self.adam_v[key] + (1 - beta2) * grad ** 2
            m_hat = self.adam_m[key] / (1 - beta1 ** self.adam_t)
            v_hat = self.adam_v[key] / (1 - beta2 ** self.adam_t)
            p[key] -= (lr * m_hat / (np.sqrt(v_hat) + eps)).astype(np.float32)
        return loss

    def copy_from(self, other: "QNetwork") -> None:
        for key in self.params:
            self.params[key][:] = other.params[key]


class DQNAgent:
    def __init__(self, args):
        self.args = args
        self.rng = np.random.default_rng(args.seed)
        self.online = QNetwork(self.rng)
        self.target = QNetwork(self.rng)
        self.target.copy_from(self.online)
        self.buffer: deque = deque(maxlen=args.buffer)
        self.total_steps = 0
        self.train_updates = 0
        self.episode = 0
        self.best_percent = 0.0

    @property
    def epsilon(self) -> float:
        if self.args.mode == "eval":
            return 0.0
        frac = min(1.0, self.total_steps / max(1, self.args.epsilon_decay))
        return self.args.epsilon_start + frac * (self.args.epsilon_end - self.args.epsilon_start)

    def act(self, state: np.ndarray) -> int:
        if random.random() < self.epsilon:
            return random.randint(0, 1)
        return int(np.argmax(self.online.q_values(state[None, :])[0]))

    def remember(self, state, action, reward, next_state, done) -> None:
        self.buffer.append((state, action, float(reward), next_state, bool(done)))

    def maybe_train(self) -> float | None:
        if self.args.mode == "eval":
            return None
        if len(self.buffer) < self.args.warmup:
            return None
        if self.total_steps % self.args.train_every != 0:
            return None
        batch = random.sample(self.buffer, min(self.args.batch, len(self.buffer)))
        states = np.stack([b[0] for b in batch])
        actions = np.asarray([b[1] for b in batch], dtype=np.int64)
        rewards = np.asarray([b[2] for b in batch], dtype=np.float32)
        next_states = np.stack([b[3] for b in batch])
        dones = np.asarray([b[4] for b in batch], dtype=np.float32)
        # Double DQN: la red online elige, la target evalúa.
        next_actions = np.argmax(self.online.q_values(next_states), axis=1)
        next_q = self.target.q_values(next_states)[np.arange(len(batch)), next_actions]
        targets = rewards + self.args.gamma * (1.0 - dones) * next_q
        loss = self.online.train_batch(states, actions, targets.astype(np.float32), self.args.lr)
        self.train_updates += 1
        if self.train_updates % self.args.target_sync == 0:
            self.target.copy_from(self.online)
        return loss

    def save(self, path: str) -> None:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        tmp = path + ".tmp.npz"
        np.savez_compressed(
            tmp,
            **{f"online_{k}": v for k, v in self.online.params.items()},
            total_steps=self.total_steps,
            episode=self.episode,
            best_percent=self.best_percent,
        )
        os.replace(tmp, path)

    def load(self, path: str) -> bool:
        if not os.path.exists(path):
            return False
        data = np.load(path)
        for key in self.online.params:
            saved = data[f"online_{key}"]
            if saved.shape != self.online.params[key].shape:
                print(f"Checkpoint incompatible en {key}: {saved.shape}", file=sys.stderr)
                return False
            self.online.params[key][:] = saved
        self.target.copy_from(self.online)
        self.total_steps = int(data["total_steps"])
        self.episode = int(data["episode"])
        self.best_percent = float(data["best_percent"])
        return True


class LineSocket:
    """Socket con buffer de líneas; tolera pausas del juego sin desconectar."""

    def __init__(self, host: str, port: int):
        self.sock = socket.create_connection((host, port), timeout=5)
        self.sock.settimeout(2.0)
        self.buffer = b""

    def send_json(self, payload: dict) -> None:
        self.sock.sendall((json.dumps(payload) + "\n").encode())

    def read_json(self) -> dict | None:
        while b"\n" not in self.buffer:
            try:
                chunk = self.sock.recv(65536)
            except socket.timeout:
                continue
            if not chunk:
                return None
            self.buffer += chunk
        line, self.buffer = self.buffer.split(b"\n", 1)
        if not line.strip():
            return {}
        return json.loads(line.decode())

    def close(self) -> None:
        try:
            self.sock.close()
        except OSError:
            pass


def connect_with_retry(host: str, port: int) -> LineSocket:
    while True:
        try:
            conn = LineSocket(host, port)
            print(f"Conectado al mod en {host}:{port}. Entra a un nivel en modo práctica.")
            return conn
        except OSError:
            print("Esperando al mod... abre Geometry Dash y entra a un nivel.", flush=True)
            time.sleep(2.0)


def run(args) -> int:
    random.seed(args.seed)
    agent = DQNAgent(args)
    if agent.load(args.checkpoint):
        print(f"Checkpoint cargado: episodio {agent.episode}, pasos {agent.total_steps}, "
              f"mejor {agent.best_percent:.1f}%, epsilon {agent.epsilon:.3f}")
    else:
        print("Red nueva. Al principio va a jugar pésimo, es normal.")

    episodes_done = 0
    try:
        while args.max_episodes == 0 or episodes_done < args.max_episodes:
            conn = connect_with_retry(args.host, args.port)
            prev_state = None
            prev_action = 0
            ep_reward = 0.0
            ep_percent = 0.0
            ep_steps = 0
            warned_control = False
            try:
                while args.max_episodes == 0 or episodes_done < args.max_episodes:
                    obs = conn.read_json()
                    if obs is None:
                        print("El mod cerró la conexión, reconectando...")
                        break
                    if obs.get("type") != "obs":
                        continue
                    if not obs.get("control", True):
                        if not warned_control:
                            print("OJO: el mod no tiene control. Activa el modo práctica "
                                  "(o desactiva 'Practice mode only' en los ajustes del mod).")
                            warned_control = True
                        prev_state = None
                        conn.send_json({"action": 0})
                        continue

                    state = featurize(obs)
                    reward = float(obs.get("reward", 0.0))
                    done = bool(obs.get("done", False))
                    percent = float(obs.get("percent", 0.0))
                    ep_percent = max(ep_percent, percent)

                    if prev_state is not None:
                        agent.remember(prev_state, prev_action, reward, state, done)
                        agent.total_steps += 1
                        ep_reward += reward
                        ep_steps += 1
                        agent.maybe_train()

                    if done:
                        agent.episode += 1
                        episodes_done += 1
                        agent.best_percent = max(agent.best_percent, ep_percent)
                        print(f"Episodio {agent.episode}: {ep_percent:.1f}% | pasos {ep_steps} | "
                              f"recompensa {ep_reward:.1f} | epsilon {agent.epsilon:.3f} | "
                              f"mejor {agent.best_percent:.1f}% | evento {obs.get('event')}",
                              flush=True)
                        if args.mode == "train" and agent.episode % args.save_every == 0:
                            agent.save(args.checkpoint)
                            print(f"Checkpoint guardado en {args.checkpoint}")
                        if obs.get("event") == "complete":
                            conn.send_json({"cmd": "reset"})
                        prev_state = None
                        ep_reward = 0.0
                        ep_percent = 0.0
                        ep_steps = 0
                        continue

                    action = agent.act(state)
                    conn.send_json({"action": action})
                    prev_state = state
                    prev_action = action
            finally:
                conn.close()
    except KeyboardInterrupt:
        print("\nDetenido por ti.")
    finally:
        if args.mode == "train":
            agent.save(args.checkpoint)
            print(f"Checkpoint guardado en {args.checkpoint} "
                  f"(episodio {agent.episode}, mejor {agent.best_percent:.1f}%)")
    return 0


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Entrena una red neuronal para Geometry Dash")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--checkpoint", default=os.path.join(os.path.dirname(__file__), "checkpoints", "gd_dqn.npz"))
    parser.add_argument("--mode", choices=["train", "eval"], default="train")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--gamma", type=float, default=0.995)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--buffer", type=int, default=100_000)
    parser.add_argument("--warmup", type=int, default=1_000)
    parser.add_argument("--train-every", type=int, default=4)
    parser.add_argument("--target-sync", type=int, default=500, help="actualizaciones entre sincronizaciones")
    parser.add_argument("--epsilon-start", type=float, default=1.0)
    parser.add_argument("--epsilon-end", type=float, default=0.05)
    parser.add_argument("--epsilon-decay", type=int, default=200_000, help="pasos para bajar epsilon")
    parser.add_argument("--save-every", type=int, default=20, help="episodios entre guardados")
    parser.add_argument("--max-episodes", type=int, default=0, help="0 = sin límite (para pruebas)")
    return parser.parse_args(argv)


if __name__ == "__main__":
    raise SystemExit(run(parse_args()))
