# 진짜 문(ESP32 또는 아두이노)에 USB 시리얼로 명령을 보내는 코드
# fake_door.py의 FakeDoor와 똑같이 쓸 수 있게 만듦 (send / update / read_state / target)
#
# 명령 형식은 docs/protocol.md 그대로: OPEN / HOLD ms / CLOSE / ALERT n  (115200, 줄바꿈 \n)

import os
import sys
import time
import serial  # pip install pyserial
from serial.tools import list_ports

BAUD = 115200
OPEN_ANGLE = 90
HIDE_PREFIXES = ("[초음파]",)  # 보드가 계속 보내는 줄은 화면에 안 찍음 (OPEN/CLOSE 로그가 묻혀서)
SHOW_KEYWORDS = ("OPEN", "CLOSE", "HOLD", "미충족", "대기", "서보")  # 숨기는 줄이라도 이 단어가 있으면 보여줌

def find_port_users(port):
    # 파이(리눅스)에서 이 포트를 이미 잡고 있는 다른 프로그램 찾기 → [(PID, 실행 명령), ...]
    if not sys.platform.startswith("linux") or not os.path.exists(port):
        return []
    target = os.path.realpath(port)
    users = []
    for pid in os.listdir("/proc"):
        if not pid.isdigit() or int(pid) == os.getpid():
            continue
        try:
            for fd in os.listdir(f"/proc/{pid}/fd"):
                if os.path.realpath(f"/proc/{pid}/fd/{fd}") == target:
                    with open(f"/proc/{pid}/cmdline", "rb") as f:
                        cmd = f.read().replace(b"\0", b" ").decode(errors="ignore").strip()
                    users.append((pid, cmd))
                    break
        except OSError:  # 끝났거나 권한이 없는 프로그램은 건너뜀
            continue
    return users


def open_port(port):
    # 포트를 열고, 못 열면 이유를 알려주고 바로 종료
    users = find_port_users(port)
    if users:
        names = "\n".join(f"  PID {pid}: {cmd}" for pid, cmd in users)
        sys.exit(f"[문] {port}를 다른 프로그램이 쓰고 있어요\n{names}\n"
                 f"→ 그 프로그램을 끄거나 'sudo fuser -k {port}' 실행 후 다시 시도하세요")
    try:
        return serial.serial_for_url(port, BAUD, timeout=0, exclusive=True)  # exclusive: 다른 프로그램이 같이 못 열게
    except serial.SerialException as e:
        msg = str(e)
        if "PermissionError" in msg or "lock" in msg:  # 윈도우는 PermissionError(액세스 거부), 파이는 lock 실패로 나옴
            hint = "다른 프로그램(시리얼 모니터, 아두이노 IDE, 다른 파이썬 등)이 포트를 쓰고 있어요. 그 프로그램을 끄고 다시 시도하세요"
        elif "Permission denied" in msg:
            hint = "포트 사용 권한이 없어요. 'sudo usermod -aG dialout $USER' 실행 후 재부팅하세요"
        else:
            found = ", ".join(p.device for p in list_ports.comports()) or "없음"
            hint = f"포트 이름을 확인하세요 (지금 연결된 포트: {found})"
        sys.exit(f"[문] {port} 열기 실패: {msg}\n→ {hint}")


class SerialDoor:
    def __init__(self, port):
        # port 예시: 윈도우 "COM3", 라즈베리파이 "/dev/ttyACM0" 또는 "/dev/ttyUSB0"
        self.ser = open_port(port)
        time.sleep(0 if port.startswith("loop") else 2)  # 보드는 연결하면 리셋되니까 잠깐 기다림
        self.ser.reset_input_buffer()
        self.buf = b""          # 아직 줄바꿈이 안 온 글자 모아두기 (줄이 잘려 보이지 않게)
        self.now = 0.0
        self.target = 0.0      # 우리가 보낸 명령 기준으로 문이 가려는 각도 (controller가 이 값을 봄)
        self.hold_until = None
        self.last_state = "(아직 상태 못 받음)"
        print(f"[문] {port} 연결됨")

    def log(self, msg):
        print(f"[{self.now:6.2f}s] [문] {msg}")

    def update(self, now):
        self.now = now
        # 보드는 HOLD 시간이 끝나면 스스로 닫음 → 여기서도 똑같이 닫힌 걸로 기억
        if self.hold_until is not None and now >= self.hold_until:
            self.target = 0.0
            self.hold_until = None
        # 보드가 보낸 글자를 모아서, 줄바꿈이 온 줄만 꺼내 읽기
        if self.ser.in_waiting:
            self.buf += self.ser.read(self.ser.in_waiting)
        while b"\n" in self.buf:
            raw, self.buf = self.buf.split(b"\n", 1)
            line = raw.decode(errors="ignore").strip()
            if not line:
                continue
            if line.startswith("STATE"):
                self.last_state = line
            elif not line.startswith(HIDE_PREFIXES) or any(k in line for k in SHOW_KEYWORDS):
                self.log(f"보드: {line}")

    def send(self, cmd):
        self.ser.write((cmd + "\n").encode())
        name = cmd.split()[0]
        if name != "HOLD":
            self.log(f"보냄: {cmd}")
        if name == "OPEN":
            self.target = OPEN_ANGLE
        elif name == "HOLD":
            self.hold_until = self.now + int(cmd.split()[1]) / 1000
        elif name == "CLOSE":
            self.target = 0.0
            self.hold_until = None

    def read_state(self):
        return self.last_state

    def close(self):
        # 끝날 때 포트를 닫아서 다음 실행 때 "포트를 열 수 없음" 에러가 안 나게
        if self.ser.is_open:
            self.ser.close()
            print("[문] 포트 닫음")