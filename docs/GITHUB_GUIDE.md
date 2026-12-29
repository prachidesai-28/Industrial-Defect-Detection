# Publishing to GitHub

Run every command in the project folder. Replace `YOUR-USERNAME`, the name and the email.

## 1. Create an empty repository

On [github.com/new](https://github.com/new), enter the name `Industrial-Defect-Detection`. Choose Public or Private.
**Do not** add a README, .gitignore or license, because an empty repository makes the first push simple.

## 2. Set up Git (once per computer)

| Command | Meaning |
|---|---|
| `git --version` | Shows that Git is installed. If not, get it from <https://git-scm.com/downloads> and restart VS Code |
| `git config --global user.name "Your Name"` | The name shown on your commits |
| `git config --global user.email "you@example.com"` | Use the email of your GitHub account. To hide it, use the `noreply` address from GitHub **Settings > Emails** |

## 3. Create the local repository and stage Week 01

| Command | Meaning |
|---|---|
| `git init` | Starts tracking this folder |
| `git branch -M main` | Names the branch `main` |
| `git add .gitignore README.md requirements.txt check_before_push.py docs` | Stages the general project files |
| `git add week01_pipeline.py week01_kaggle_notebook.ipynb verify_local.py week01_output` | Stages Week 01 |
| `git status` | Lists what will be committed |
| `python check_before_push.py` | Must say `SAFE TO PUSH` |
| `git commit -m "Week 01 - Industrial Image Dataset Collection and Defect Annotation"` | Saves the first version |

## 4. Commit Week 02

| Command | Meaning |
|---|---|
| `git add .` | Stages everything that is left, except what `.gitignore` excludes |
| `python check_before_push.py` | Must say `SAFE TO PUSH` |
| `git commit -m "Week 02 - Image Normalization, Lighting Correction and Defect-Preserving Augmentation"` | Saves the second version |

## 5. Connect and push

| Command | Meaning |
|---|---|
| `git remote add origin https://github.com/YOUR-USERNAME/Industrial-Defect-Detection.git` | Tells Git where the GitHub repository is |
| `git remote -v` | Shows the address, so you can check it |
| `git push -u origin main` | Uploads both commits. On Windows a browser window opens for signing in |

Sign in only in that browser window. Never type a password or token into a file or into a command.

## 6. Verify

| Command | Meaning |
|---|---|
| `git status` | Should say `Your branch is up to date with 'origin/main'` and `nothing to commit` |
| `git ls-files` | Lists every uploaded file |
| `git log --oneline` | Shows the two commits |

Then refresh the GitHub page. The README and its pictures should appear, with 2 commits. There should be no `organized_dataset`, `data/processed` or `kaggle.json`.

## Later updates

```
git add .
python check_before_push.py
git commit -m "Describe the change"
git push
```

## Troubleshooting

| Message | Fix |
|---|---|
| `git is not recognized` | Install Git and restart VS Code |
| `Please tell me who you are` | Do step 2 |
| `remote origin already exists` | `git remote set-url origin https://github.com/YOUR-USERNAME/Industrial-Defect-Detection.git` |
| `Repository not found` | Check the username and name in `git remote -v`, and that you signed in to the right account |
| `rejected ... fetch first` | The GitHub repository is not empty. If it only has a file GitHub created, delete the repository, create it empty and push again |
| `LF will be replaced by CRLF` | Only a notice about line endings; ignore it |
| `file exceeds 100 MB` | A large file was committed. Run `python check_before_push.py` to find it |

If a password or token was ever pushed, cancel it on Kaggle or GitHub at once. Deleting the file is not enough, because Git keeps old versions.
