"""Command-line demo for the no-hardware radar replay prototype."""

from __future__ import annotations

import sys

from .demo import run_all_scenarios


def main() -> None:
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            try:
                reconfigure(encoding="utf-8")
            except (AttributeError, ValueError):
                pass

    results = run_all_scenarios()
    print("隐私保护非接触式跌倒监测 - 无硬件回放演示")
    print("说明：当前数据为合成雷达点云，仅用于验证软件闭环。")

    for result in results:
        print("\n" + "=" * 68)
        print(f"场景: {result.scenario}")
        print(
            f"处理帧数: {result.frames_processed} | "
            f"最终告警状态: {result.final_alert_state.value}"
        )
        print("检测时间线:")
        for event in result.detection_events:
            print(
                f"  [{event.timestamp:5.1f}s] "
                f"{event.status.value:<9} | {event.message}"
            )

        print("告警时间线:")
        if not result.alert_events:
            print("  无告警")
        for event in result.alert_events:
            print(
                f"  [{event.timestamp:5.1f}s] "
                f"L{int(event.level)} {event.state.value:<20} | {event.message}"
            )

    print("\n" + "=" * 68)
    print("演示完成：正常活动不误报；疑似恢复会取消；无响应时逐级升级。")


if __name__ == "__main__":
    main()
