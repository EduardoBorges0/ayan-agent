import sys
from pathlib import Path

from controller.desktop_controller import AyanApi, DesktopRuntime
from load_env import DESKTOP_APPROVAL_TIMEOUT_SECONDS, USER_CONFIG_DIR


def _has_webview2() -> bool:
    import winreg

    runtime = r"SOFTWARE\Microsoft\EdgeUpdate\Clients\{F3017226-FE2A-4295-8BDF-00C3A9A7E4C5}"
    for hive in (winreg.HKEY_LOCAL_MACHINE, winreg.HKEY_CURRENT_USER):
        for view in (winreg.KEY_WOW64_32KEY, winreg.KEY_WOW64_64KEY):
            try:
                with winreg.OpenKey(hive, runtime, access=winreg.KEY_READ | view) as key:
                    version, _ = winreg.QueryValueEx(key, "pv")
                if any(int(part) for part in version.split(".")):
                    return True
            except (OSError, ValueError, AttributeError):
                continue
    return False


def launch() -> int:
    if sys.platform != "win32":
        print("A interface desktop do Ayan requer Windows.")
        return 1
    try:
        import webview
        from webview.errors import WebViewException
    except ImportError:
        print("Instale a interface com python -m pip install -r requirements-desktop.txt.")
        return 1
    if not _has_webview2():
        print("Instale o Microsoft Edge WebView2 Runtime para abrir o Ayan: https://developer.microsoft.com/microsoft-edge/webview2/")
        return 1

    runtime = DesktopRuntime(approval_timeout=max(1, DESKTOP_APPROVAL_TIMEOUT_SECONDS))

    def pick_folder():
        selected = window.create_file_dialog(webview.FileDialog.FOLDER)
        return selected[0] if selected else None

    def window_action(action):
        actions = {
            "minimize": window.minimize,
            "maximize": window.maximize,
            "restore": window.restore,
            "close": window.destroy,
        }
        actions[action]()

    api = AyanApi(runtime, pick_folder, window_action)
    try:
        page = Path(__file__).with_name("assets") / "index.html"
        window = webview.create_window(
            "Ayan", url=page.as_uri(), js_api=api, width=1220, height=820, min_size=(400, 560),
            frameless=True, easy_drag=False, text_select=True, zoomable=True, background_color="#150F1C",
        )
        webview.start(
            gui="edgechromium", http_server=False, private_mode=False,
            storage_path=str((USER_CONFIG_DIR / "webview").resolve()),
        )
    except (WebViewException, ImportError):
        print("Não foi possível abrir a janela. Confirme se o runtime Microsoft Edge WebView2 está instalado.")
        return 1
    finally:
        runtime.close()
    return 0
