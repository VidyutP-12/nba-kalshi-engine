# Windows setup, from scratch

Do these in order. Each step says what it is for. If anything prints an error,
copy the whole error into the project thread; errors are information, not failure.

## 0. The terminal in 60 seconds

A terminal is a text window where you type commands. On Windows we use
**PowerShell** (inside VS Code later). Useful commands:

| Command | Meaning |
|---|---|
| `pwd` | Print the folder you are in ("working directory") |
| `ls` | List files in this folder |
| `cd projects` | Go into the `projects` folder; `cd ..` goes up one level |
| `mkdir projects` | Make a new folder |
| Up arrow | Repeat a previous command |
| Tab | Autocomplete a file or folder name |
| Ctrl+C | Stop a running command |

## 1. Install Python 3.13

1. Open PowerShell (Start menu, type "PowerShell").
2. Run: `winget install Python.Python.3.13`
   (or download the installer from python.org and **tick "Add python.exe to PATH"**).
3. Close and reopen PowerShell, then check: `py --version` should print `Python 3.13.x`.

`py` is the Windows Python launcher. It always finds your installed Python.

## 2. Install Git

1. `winget install Git.Git`, then reopen PowerShell.
2. `git --version` should print a version.
3. Tell Git who you are (this is stamped on every commit):
   ```powershell
   git config --global user.name "Your Name"
   git config --global user.email "the-email-on-your-github-account"
   git config --global init.defaultBranch main
   ```

## 3. VS Code and extensions

You already have VS Code. Install these extensions (Ctrl+Shift+X, search the name):

- **Python** (Microsoft): runs and understands Python code
- **Pylance** (Microsoft): autocomplete and type checking
- **Python Debugger** (Microsoft): breakpoints and step-through debugging
- Optional: **GitLens** (Git history in the editor), **Markdown Preview Mermaid Support** (renders the architecture diagram)

## 4. Create the GitHub repository

1. Sign in at github.com, click **New repository**.
2. Name: `nba-kalshi-engine`. Visibility: **Private for now** (make it public
   once the README and results are ready). Do **not** add a README or .gitignore
   (we have our own).
3. Copy the HTTPS URL it shows, like `https://github.com/<you>/nba-kalshi-engine.git`.

## 5. Get the starter files and connect them to GitHub

```powershell
mkdir $HOME\projects
cd $HOME\projects
git clone https://github.com/<you>/nba-kalshi-engine.git
cd nba-kalshi-engine
```

Then tell Claude in the thread "repo folder is ready" and grant access to
`C:\Users\<you>\projects\nba-kalshi-engine` when asked; Claude copies the starter
files in. Open the folder in VS Code: `code .`

## 6. Virtual environment

A **virtual environment** is a private copy of Python for this project, so the
libraries we install here cannot break other projects (and vice versa).

```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
```

If PowerShell refuses with "running scripts is disabled", run this once, then retry:
```powershell
Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned
```

When active, your prompt starts with `(.venv)`. In VS Code press Ctrl+Shift+P,
choose **Python: Select Interpreter**, and pick the one inside `.venv`.

## 7. Install dependencies and run the tests

```powershell
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install -e .
python -m pytest
```

Always use `python -m pip` and `python -m pytest`, not bare `pip` / `pytest`. Windows Smart App Control can block the small unsigned `pip.exe` / `pytest.exe` launchers, while the signed `python.exe` is allowed. `python -m X` runs module X with that Python, so it is also guaranteed to use the `.venv`.

`pip install -e .` installs our own package in "editable" mode, so
`import nba_kalshi` works from anywhere in the project and picks up your edits
immediately. You should see `17 passed`.

## 8. Check the data sources from your network

```powershell
python scripts/check_sources.py
```

Paste the output into the thread. This decides whether stats.nba.com works for us.

## 9. First commit and push

```powershell
git status            # see what changed
git add .             # stage everything not in .gitignore
git status            # confirm .env and .venv are NOT listed
git commit -m "Project scaffold, contract economics module, data source check"
git push              # upload to GitHub
```

Vocabulary: **stage** = choose what goes in the next snapshot; **commit** = save
the snapshot locally with a message; **push** = upload commits to GitHub.

## 10. Debugging in VS Code

1. Open `tests/test_economics.py`.
2. Click left of a line number to set a red-dot **breakpoint**.
3. Open the Testing panel (flask icon), right-click a test, **Debug Test**.
4. Execution pauses at the breakpoint. Hover over variables to see values;
   F10 steps over a line, F11 steps into a function, F5 continues.
