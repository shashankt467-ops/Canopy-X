"""Local, session-only Adaption sign-in."""
import os
import subprocess
import tkinter as tk
import webbrowser
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Thread
from tkinter import ttk

from adaption_import import list_datasets


def open_lab(url):
    brave = Path(os.environ.get("ProgramFiles", "C:/Program Files")) / "BraveSoftware/Brave-Browser/Application/brave.exe"
    if brave.is_file():
        subprocess.Popen([str(brave), url], env={k:v for k,v in os.environ.items() if k != "ADAPTION_API_KEY"})
    else:
        webbrowser.open(url)


def connect():
    root = tk.Tk()
    root.title("Canopy-X · Connect Adaption")
    frame = ttk.Frame(root, padding=24)
    frame.pack(fill='both', expand=True)
    ttk.Label(frame, text="Connect Adaption AI", font=("Segoe UI",16,"bold")).pack(anchor="w")
    ttk.Label(frame, text="Paste your new API key below. It stays in this session.").pack(anchor="w",pady=10)
    entry = ttk.Entry(frame, show="●", width=56)
    entry.pack(fill="x")
    status = tk.StringVar(value="Connecting checks access. Generation requires a separate click in Field Lab.")
    ttk.Label(frame, textvariable=status, wraplength=385).pack(anchor="w",pady=12)
    button = ttk.Button(frame, text="Connect and open Field Lab")
    button.pack(anchor="e")
    pool = ThreadPoolExecutor(max_workers=1)

    def start(key):
        list_datasets(key)
        from server import app, make_server
        http = make_server("127.0.0.1",0,app,threaded=True)
        os.environ["ADAPTION_API_KEY"] = key
        Thread(target=http.serve_forever,daemon=True).start()
        return f"http://127.0.0.1:{http.server_port}/#lab"

    def finish(task):
        if not task.done():
            root.after(150,finish,task)
            return
        button.configure(state="normal")
        try:
            url = task.result()
        except Exception as error:
            status.set(str(error) if isinstance(error,ValueError) else
                       f"Local startup failed ({type(error).__name__}). Check project dependencies.")
            entry.configure(state="normal")
            entry.focus_set()
            return
        entry.pack_forget()
        status.set(f"Connected. Keep this window open.\n{url}\nChoose Estimate credits for 40 examples.")
        button.configure(text="Reopen Field Lab",command=lambda:open_lab(url))
        open_lab(url)

    def submit():
        if button.instate(['disabled']) or not entry.winfo_ismapped():
            return
        key=entry.get().strip()
        entry.delete(0,'end')
        if not key or not key.isascii() or not key.isprintable() or ' ' in key:
            status.set("Paste only the API key, without quotes or spaces.")
            return
        entry.configure(state="disabled")
        button.configure(state="disabled")
        status.set("Checking access with Adaption…")
        finish(pool.submit(start,key))

    button.configure(command=submit)
    entry.bind('<Return>',lambda event:submit())
    entry.focus_set()
    root.mainloop()
    pool.shutdown(wait=False)


if __name__ == "__main__":
    connect()
