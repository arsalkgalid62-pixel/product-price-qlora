# Push to GitHub

Repository: **https://github.com/arsalkgalid62-pixel/product-price-qlora**

## 1. Create the repository on GitHub

1. Go to [github.com/new](https://github.com/new)
2. Repository name: `product-price-qlora`
3. Visibility: **Public**
4. Do **not** add README, .gitignore, or license (this project already has them)
5. Click **Create repository**

## 2. Push from your machine

```bash
cd "c:/Users/Arsal Kamran/Desktop/llm engineering/product-price-qlora"

git remote add origin https://github.com/arsalkgalid62-pixel/product-price-qlora.git
# If remote already exists:
# git remote set-url origin https://github.com/arsalkgalid62-pixel/product-price-qlora.git

git push -u origin main
```

When prompted, sign in with your GitHub account (`arsalkgalid62-pixel`) or use a [Personal Access Token](https://github.com/settings/tokens) as the password.

### SSL errors on Windows

```bash
GIT_SSL_NO_VERIFY=true git push -u origin main
```

## 3. Verify

Open: https://github.com/arsalkgalid62-pixel/product-price-qlora

The README should render with full documentation (architecture diagram, training guide, env table).

## Optional: GitHub CLI

```bash
gh auth login
gh repo create product-price-qlora --public --source=. --remote=origin --push
```
