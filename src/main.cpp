#include <Geode/Geode.hpp>
#include <Geode/binding/GameObject.hpp>
#include <Geode/binding/PlayerObject.hpp>
#include <Geode/modify/PlayLayer.hpp>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include <arpa/inet.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>

using namespace geode::prelude;

namespace {

double finiteOr(double value, double fallback = 0.0) {
    return std::isfinite(value) ? value : fallback;
}

bool isRelevantObject(GameObject* obj) {
    if (!obj) return false;
    switch (obj->m_objectType) {
        case GameObjectType::Decoration:
        case GameObjectType::Modifier:
        case GameObjectType::EnterEffectObject:
            return false;
        default:
            return true;
    }
}

// Tiny loopback-only NDJSON bridge. The Python trainer connects to us;
// we stream observations and it streams back {"action": 0|1} lines.
struct Bridge {
    std::atomic<bool> running{false};
    std::atomic<bool> clientConnected{false};
    std::atomic<int> desiredAction{0};
    std::atomic<bool> resetRequested{false};

    std::mutex sendMutex;
    int clientFd = -1;
    int port = 8765;

    void start(int requestedPort) {
        if (running.exchange(true)) return;
        port = requestedPort;
        std::thread([this] { serverLoop(); }).detach();
    }

    void closeClientIf(int fd) {
        std::lock_guard<std::mutex> lock(sendMutex);
        if (clientFd == fd && fd >= 0) {
            ::shutdown(fd, SHUT_RDWR);
            ::close(fd);
            clientFd = -1;
        }
        clientConnected = false;
        desiredAction = 0;
    }

    bool sendLine(std::string const& line) {
        std::lock_guard<std::mutex> lock(sendMutex);
        if (clientFd < 0) return false;
        std::string payload = line + "\n";
        size_t sent = 0;
        while (sent < payload.size()) {
            ssize_t n = ::send(clientFd, payload.data() + sent, payload.size() - sent, MSG_NOSIGNAL);
            if (n <= 0) {
                int fd = clientFd;
                clientFd = -1;
                clientConnected = false;
                desiredAction = 0;
                ::shutdown(fd, SHUT_RDWR);
                ::close(fd);
                return false;
            }
            sent += static_cast<size_t>(n);
        }
        return true;
    }

    void handleClientLine(std::string const& line) {
        if (line.find("\"reset\"") != std::string::npos &&
            (line.find("true") != std::string::npos || line.find("\"cmd\"") != std::string::npos)) {
            resetRequested = true;
            desiredAction = 0;
            return;
        }
        auto pos = line.find("\"action\"");
        if (pos == std::string::npos) return;
        auto digit = line.find_first_of("01", pos);
        if (digit != std::string::npos) {
            desiredAction = (line[digit] == '1') ? 1 : 0;
        }
    }

    void serverLoop() {
        int listenFd = ::socket(AF_INET, SOCK_STREAM, 0);
        if (listenFd < 0) {
            log::warn("[GDNeuroTrainer] Could not create socket");
            running = false;
            return;
        }
        int yes = 1;
        ::setsockopt(listenFd, SOL_SOCKET, SO_REUSEADDR, &yes, sizeof(yes));

        sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_port = htons(static_cast<uint16_t>(port));
        addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK); // 127.0.0.1 only

        if (::bind(listenFd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0 ||
            ::listen(listenFd, 1) != 0) {
            log::warn("[GDNeuroTrainer] Could not listen on 127.0.0.1:{}", port);
            ::close(listenFd);
            running = false;
            return;
        }
        log::info("[GDNeuroTrainer] Listening on 127.0.0.1:{}", port);

        while (running) {
            pollfd pfd{};
            pfd.fd = listenFd;
            pfd.events = POLLIN;
            if (::poll(&pfd, 1, 500) <= 0) continue;

            int fd = ::accept(listenFd, nullptr, nullptr);
            if (fd < 0) continue;

            int one = 1;
            ::setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
            timeval timeout{};
            timeout.tv_sec = 0;
            timeout.tv_usec = 200000; // never block the game thread for long
            ::setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &timeout, sizeof(timeout));

            {
                std::lock_guard<std::mutex> lock(sendMutex);
                clientFd = fd;
            }
            clientConnected = true;
            desiredAction = 0;
            log::info("[GDNeuroTrainer] Trainer connected");
            sendLine("{\"type\":\"hello\",\"protocol\":1,\"mod\":\"karma.gd-neuro-trainer\"}");

            std::string buffer;
            char chunk[4096];
            while (running) {
                ssize_t n = ::recv(fd, chunk, sizeof(chunk), 0);
                if (n <= 0) break;
                buffer.append(chunk, static_cast<size_t>(n));
                if (buffer.size() > 65536) buffer.clear();
                size_t newline;
                while ((newline = buffer.find('\n')) != std::string::npos) {
                    handleClientLine(buffer.substr(0, newline));
                    buffer.erase(0, newline + 1);
                }
            }
            closeClientIf(fd);
            log::info("[GDNeuroTrainer] Trainer disconnected");
        }
        ::close(listenFd);
    }
};

Bridge& bridge() {
    static Bridge instance;
    return instance;
}

struct CachedObject {
    GameObject* obj;
    float x;
};

} // namespace

class $modify(NeuroPlayLayer, PlayLayer) {
    struct Fields {
        double accumulator = 0.0;
        double labelTimer = 0.0;
        float lastPercent = 0.0f;
        int step = 0;
        bool episodeActive = true;
        bool pendingDone = false;
        std::string pendingEvent;
        bool appliedAction = false;
        CCLabelBMFont* label = nullptr;
        std::vector<CachedObject> cachedObjects;
        int cachedObjectCount = -1;
    };

    bool init(GJGameLevel* level, bool useReplay, bool dontCreateObjects) {
        if (!PlayLayer::init(level, useReplay, dontCreateObjects)) return false;

        auto* mod = Mod::get();
        if (mod->getSettingValue<bool>("enabled")) {
            bridge().start(static_cast<int>(mod->getSettingValue<int64_t>("port")));
        }
        bridge().desiredAction = 0;
        m_fields->appliedAction = false;
        m_fields->episodeActive = true;
        m_fields->pendingDone = false;
        m_fields->step = 0;
        m_fields->lastPercent = this->getCurrentPercent();

        auto winSize = CCDirector::get()->getWinSize();
        auto* label = CCLabelBMFont::create("NEURO: esperando entrenador", "bigFont.fnt");
        label->setScale(0.32f);
        label->setOpacity(210);
        label->setAnchorPoint({0.0f, 1.0f});
        label->setPosition({8.0f, winSize.height - 8.0f});
        this->addChild(label, 1000);
        m_fields->label = label;
        return true;
    }

    void resetLevel() {
        PlayLayer::resetLevel();
        m_fields->episodeActive = true;
        m_fields->pendingDone = false;
        m_fields->pendingEvent.clear();
        m_fields->step = 0;
        m_fields->accumulator = 0.0;
        m_fields->lastPercent = this->getCurrentPercent();
        bridge().desiredAction = 0;
    }

    void destroyPlayer(PlayerObject* player, GameObject* object) {
        bool isPlayer1 = (player == m_player1);
        PlayLayer::destroyPlayer(player, object);
        if (isPlayer1 && m_fields->episodeActive && !m_fields->pendingDone) {
            m_fields->pendingDone = true;
            m_fields->pendingEvent = "death";
        }
    }

    void levelComplete() {
        PlayLayer::levelComplete();
        if (m_fields->episodeActive && !m_fields->pendingDone) {
            m_fields->pendingDone = true;
            m_fields->pendingEvent = "complete";
        }
    }

    void postUpdate(float dt) {
        PlayLayer::postUpdate(dt);
        tick(dt);
    }

    void rebuildObjectCache() {
        m_fields->cachedObjects.clear();
        if (!m_objects) {
            m_fields->cachedObjectCount = 0;
            return;
        }
        m_fields->cachedObjects.reserve(static_cast<size_t>(m_objects->count()));
        for (int i = 0; i < m_objects->count(); ++i) {
            auto* obj = static_cast<GameObject*>(m_objects->objectAtIndex(i));
            if (!isRelevantObject(obj)) continue;
            m_fields->cachedObjects.push_back({obj, obj->getPosition().x});
        }
        std::sort(m_fields->cachedObjects.begin(), m_fields->cachedObjects.end(),
                  [](CachedObject const& a, CachedObject const& b) { return a.x < b.x; });
        m_fields->cachedObjectCount = m_objects->count();
    }

    void applyAction(bool down) {
        if (down == m_fields->appliedAction) return;
        m_fields->appliedAction = down;
        this->handleButton(down, static_cast<int>(PlayerButton::Jump), true);
    }

    void tick(float dt) {
        auto* mod = Mod::get();
        if (!mod->getSettingValue<bool>("enabled") || !m_player1) {
            applyAction(false);
            return;
        }
        bridge().start(static_cast<int>(mod->getSettingValue<int64_t>("port")));

        bool practiceOnly = mod->getSettingValue<bool>("practice-only");
        bool controlAllowed = !practiceOnly || m_isPracticeMode;
        bool connected = bridge().clientConnected.load();

        if (bridge().resetRequested.exchange(false)) {
            applyAction(false);
            m_fields->pendingDone = false;
            this->resetLevel();
            return;
        }

        // Between death/completion and the next reset there is no episode:
        // do not stream observations or buffer a jump for the respawn.
        if (!m_fields->episodeActive) {
            applyAction(false);
            return;
        }

        // Apply the latest action every frame, not only on decision ticks,
        // so the trainer's choice lands with minimum delay.
        applyAction(connected && controlAllowed && bridge().desiredAction.load() == 1);

        m_fields->labelTimer += dt;
        if (m_fields->label && m_fields->labelTimer > 0.5) {
            m_fields->labelTimer = 0.0;
            std::ostringstream text;
            text << "NEURO: " << (connected ? "entrenando" : "esperando entrenador")
                 << " | " << std::fixed << std::setprecision(1) << this->getCurrentPercent() << "%";
            if (!controlAllowed) text << " | activa practica";
            m_fields->label->setString(text.str().c_str());
        }

        if (!connected) {
            m_fields->pendingDone = false;
            return;
        }

        int decisionHz = static_cast<int>(mod->getSettingValue<int64_t>("decision-hz"));
        decisionHz = std::clamp(decisionHz, 10, 120);
        m_fields->accumulator += dt;
        double interval = 1.0 / static_cast<double>(decisionHz);
        if (m_fields->accumulator < interval && !m_fields->pendingDone) return;
        m_fields->accumulator = std::fmod(m_fields->accumulator, interval);

        sendObservation(controlAllowed);
    }

    void sendObservation(bool controlAllowed) {
        auto* player = m_player1;
        auto pos = player->getPosition();
        float percent = this->getCurrentPercent();

        bool done = m_fields->pendingDone;
        std::string event = done ? m_fields->pendingEvent : "step";
        double reward = 0.01; // small survival reward per decision
        if (m_fields->episodeActive) {
            reward += std::max(0.0f, percent - m_fields->lastPercent);
        }
        if (event == "death") reward -= 10.0;
        if (event == "complete") reward += 50.0;
        m_fields->lastPercent = percent;
        m_fields->step += 1;

        if (!m_objects || m_fields->cachedObjectCount != m_objects->count()) {
            rebuildObjectCache();
        }

        double lookahead = static_cast<double>(Mod::get()->getSettingValue<int64_t>("lookahead"));
        struct ObjOut { int id; int type; double dx; double dy; double w; double h; };
        std::vector<ObjOut> objects;
        auto& cache = m_fields->cachedObjects;
        auto begin = std::lower_bound(cache.begin(), cache.end(), pos.x - 250.0f,
                                      [](CachedObject const& item, float value) { return item.x < value; });
        for (auto it = begin; it != cache.end() && it->x < pos.x + lookahead + 250.0f; ++it) {
            auto* obj = it->obj;
            if (!obj) continue;
            auto objPos = obj->getPosition();
            double dx = static_cast<double>(objPos.x - pos.x);
            double dy = static_cast<double>(objPos.y - pos.y);
            if (dx < -40.0 || dx > lookahead || dy < -360.0 || dy > 360.0) continue;
            auto size = obj->getContentSize();
            objects.push_back({
                obj->m_objectID,
                static_cast<int>(obj->m_objectType),
                dx, dy,
                std::abs(static_cast<double>(size.width * obj->getScaleX())),
                std::abs(static_cast<double>(size.height * obj->getScaleY())),
            });
        }
        std::sort(objects.begin(), objects.end(),
                  [](ObjOut const& a, ObjOut const& b) { return a.dx < b.dx; });
        if (objects.size() > 16) objects.resize(16);

        std::ostringstream out;
        out << std::fixed << std::setprecision(3);
        out << "{\"type\":\"obs\""
            << ",\"step\":" << m_fields->step
            << ",\"level_id\":" << (m_level ? m_level->m_levelID.value() : 0)
            << ",\"percent\":" << finiteOr(percent)
            << ",\"reward\":" << finiteOr(reward)
            << ",\"done\":" << (done ? "true" : "false")
            << ",\"event\":\"" << event << "\""
            << ",\"practice\":" << (m_isPracticeMode ? "true" : "false")
            << ",\"control\":" << (controlAllowed ? "true" : "false")
            << ",\"player\":{"
            << "\"x\":" << finiteOr(pos.x)
            << ",\"y\":" << finiteOr(pos.y)
            << ",\"vx\":" << finiteOr(player->getCurrentXVelocity())
            << ",\"vy\":" << finiteOr(player->m_yVelocity)
            << ",\"rotation\":" << finiteOr(player->getRotation())
            << ",\"on_ground\":" << (player->m_isOnGround ? "true" : "false")
            << ",\"upside_down\":" << (player->m_isUpsideDown ? "true" : "false")
            << ",\"dead\":" << (player->m_isDead ? "true" : "false")
            << ",\"gravity\":" << finiteOr(player->m_gravity)
            << ",\"gravity_mod\":" << finiteOr(player->m_gravityMod)
            << ",\"speed\":" << finiteOr(player->m_playerSpeed)
            << ",\"speed_mult\":" << finiteOr(player->m_speedMultiplier)
            << ",\"vehicle_size\":" << finiteOr(player->m_vehicleSize)
            << ",\"dashing\":" << (player->m_isDashing ? "true" : "false")
            << ",\"holding\":" << (m_fields->appliedAction ? "true" : "false")
            << ",\"ship\":" << (player->m_isShip ? "true" : "false")
            << ",\"ball\":" << (player->m_isBall ? "true" : "false")
            << ",\"ufo\":" << (player->m_isBird ? "true" : "false")
            << ",\"wave\":" << (player->m_isDart ? "true" : "false")
            << ",\"robot\":" << (player->m_isRobot ? "true" : "false")
            << ",\"spider\":" << (player->m_isSpider ? "true" : "false")
            << ",\"swing\":" << (player->m_isSwing ? "true" : "false")
            << "},\"objects\":[";
        for (size_t i = 0; i < objects.size(); ++i) {
            if (i) out << ",";
            auto const& o = objects[i];
            out << "[" << o.id << "," << o.type << "," << finiteOr(o.dx) << "," << finiteOr(o.dy)
                << "," << finiteOr(o.w) << "," << finiteOr(o.h) << "]";
        }
        out << "]}";

        bridge().sendLine(out.str());

        if (done) {
            m_fields->pendingDone = false;
            m_fields->pendingEvent.clear();
            m_fields->episodeActive = false;
            bridge().desiredAction = 0;
            applyAction(false);
        }
    }
};
