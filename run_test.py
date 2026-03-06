import subprocess
import time
import sys
from pathlib import Path


def main():
    print("🚀 启动自动化集成测试 (LUCB 策略)...")

    # 保存所有的子进程以便最后统一清理
    processes = []

    try:
        # 1. 启动 Fast Worker
        print("启动 Fast Worker (Port 50051)...")
        p_fast = subprocess.Popen(
            [sys.executable, "-m", "src.worker.server", "--profile", "fast"])
        processes.append(p_fast)

        # 2. 启动 Slow Worker
        print("启动 Slow Worker (Port 50052)...")
        p_slow = subprocess.Popen(
            [sys.executable, "-m", "src.worker.server", "--profile", "slow"])
        processes.append(p_slow)

        # 等待 Worker 启动完全
        time.sleep(2)

        # 3. 启动 Router (使用刚刚写好的 linucb 策略)
        print("启动 Router (Policy: linucb)...")
        p_router = subprocess.Popen(
            [sys.executable, "-m", "src.router.service", "linucb"])
        processes.append(p_router)

        # 等待 Router 启动完全
        time.sleep(2)

        # 4. 运行 Client 发送测试请求
        # 注意：service.py 中 hardcode 的端口是 9000，这里保持一致
        print("🌊 运行 Client 开始发送请求...")
        client_process = subprocess.run(
            [sys.executable, "-m", "src.client.workload",
                "--target", "localhost:9000", "--requests", "100"]
        )

        if client_process.returncode == 0:
            print("\n✅ 测试成功执行完毕！")
        else:
            print("\n❌ 客户端执行时出现错误。")

    except KeyboardInterrupt:
        print("\n⏹ 检测到 Ctrl+C，准备清理进程...")
    finally:
        print("🧹 正在清理后台进程 (Router & Workers)...")
        for p in processes:
            p.terminate()
            try:
                p.wait(timeout=3)
            except subprocess.TimeoutExpired:
                p.kill()  # 如果 terminate 关不掉，强制 kill
        print("✨ 环境清理完成。")


if __name__ == "__main__":
    main()
