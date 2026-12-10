@echo off
cd /d "%~dp0"

echo === K-Foods GitHub Upload ===
git status -s

set "msg="
set /p "msg=Enter commit message (press Enter for 'Update K-Foods'): "
if "%msg%"=="" set "msg=Update K-Foods"

git add -A
git diff --cached --quiet
if %errorlevel% equ 0 (
    echo No new changes to commit.
) else (
    git commit -m "%msg%"
    if errorlevel 1 (
        echo Commit failed.
        pause
        exit /b 1
    )
)

echo Pushing to GitHub...
git push origin main
if errorlevel 1 (
    echo Push failed. Check your internet connection or GitHub login.
    pause
    exit /b 1
)

echo.
echo Done! Your site will update shortly at:
echo https://tayu1.github.io/K-Foods/
pause
