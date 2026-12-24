"""Command-line entry for local paper and image management."""
import argparse
from contextlib import closing
import json
import os
from pathlib import Path
import sys


def parser():
    app = argparse.ArgumentParser(description="本地 AI 文献与图像管理助手")
    commands = app.add_subparsers(dest="command", required=True)
    for cmd, help_text in [
        ("index_papers", "递归索引 PDF 文献"),
        ("index_images", "递归索引图片"),
        ("add_paper", "将一份论文归入主题子目录"),
        ("organize_papers", "递归整理目录内的论文"),
        ("search_paper", "按自然语言检索文献"),
        ("search_image", "通过文字查找图片"),
    ]:
        p = commands.add_parser(cmd, help=help_text, description=help_text)
        if cmd.startswith("search"):
            p.add_argument("query", help="自然语言查询，含空格时请加引号")
            p.add_argument("-k", "--top-k", type=int, default=5, help="结果条数，默认 5")
            p.add_argument("--files-only", action="store_true", help="只返回文件路径")
        else:
            p.add_argument("path", type=Path, help="PDF 文件" if cmd == "add_paper" else "目录")
        if cmd in ("add_paper", "organize_papers"):
            p.add_argument("--topics", required=True, help="逗号分隔的候选主题")
            p.add_argument("--dry-run", action="store_true", help="仅预览，不移动文件")
        p.add_argument("--home", type=Path, default=os.getenv("LIBRARY_AI_HOME") or
                       Path(__file__).resolve().parent / ".library", help="索引与模型的根目录")
        p.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
        p.add_argument("--json", action="store_true", help="标准输出改为 JSON")
        p.add_argument("--html", type=Path, help="另存一份可离线浏览的结果页")
    return app


def execute(args, encoder=None):
    if args.html and args.html.suffix.lower() not in (".html", ".htm"):
        raise ValueError("预览文件扩展名应为 .html 或 .htm")
    from library_ai.storage import connect
    from library_ai.retrieval import index, search
    home = args.home.expanduser().resolve()
    if encoder is None:
        from library_ai.encoders import Encoders
        encoder = Encoders(home, device=args.device)
    cmd = args.command
    with closing(connect(home)) as db:
        if cmd.startswith("search"):
            payload = search(args.query, cmd.removeprefix("search_"), args.top_k, encoder, db)
        else:
            path = args.path.expanduser()
            if path.is_symlink():
                raise ValueError("请直接指定目标文件或目录，不使用符号链接")
            if cmd.startswith("index"):
                payload = index(path.resolve(), "paper" if cmd == "index_papers" else "image", encoder, db)
            else:
                from library_ai.organize import organize
                payload = organize(path, args.topics, args.dry_run, cmd == "add_paper", encoder, db)
    if args.html:
        from library_ai.preview import write_preview
        args.html.parent.mkdir(exist_ok=True, parents=True)
        write_preview(payload, args.html)
    return payload


def display(args, payload):
    rows = payload["results"]
    if getattr(args, "files_only", False):
        paths = [r["path"] for r in rows]
        print(json.dumps(paths, ensure_ascii=False) if args.json else "\n".join(paths))
        return
    if args.json:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return
    if args.command.startswith("search"):
        if not rows:
            print("库中没有可检索的文件，请先运行对应的 index 命令。")
        for i, row in enumerate(rows, 1):
            print(f"{i}. {row['path']}  [{row['score']:.4f}]")
            if "snippet" in row:
                print(f"   {row['title']}  ·  第 {row['page']} 页\n   {row['snippet']}")
        return
    if getattr(args, "dry_run", False):
        print("预览模式，未移动文件")
    for row in rows:
        detail = f"{row['source']} -> " if row.get("source") else ""
        print(f"[{row['status']}] {detail}{row['path']} {row.get('error', '')}".rstrip())
    print(f"共处理 {len(rows)} 个文件，失败 {sum(r['status']=='error' for r in rows)} 个")


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        payload = execute(args)
        display(args, payload)
        return int(any(r.get("status") == "error" for r in payload["results"]))
    except Exception as exc:
        print(f"操作失败：{exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
