using System;
using System.ComponentModel;
using System.Diagnostics;
using System.IO;
using System.Windows.Forms;

internal static class AyanLauncher
{
    [STAThread]
    private static int Main()
    {
        var appFolder = new DirectoryInfo(AppDomain.CurrentDomain.BaseDirectory);
        if (appFolder.Parent == null)
        {
            return ShowError("Abra o Ayan.exe na pasta dist do projeto Ayan.");
        }

        var project = appFolder.Parent.FullName;
        var python = Path.Combine(project, ".venv", "Scripts", "python.exe");

        if (!File.Exists(python) || !File.Exists(Path.Combine(project, "desktop", "__main__.py")))
        {
            return ShowError(
                "Abra o Ayan.exe na pasta dist do projeto Ayan. " +
                "Se o ambiente Python ainda não foi instalado, execute install.ps1 -Desktop na pasta do projeto.");
        }

        try
        {
            var startInfo = new ProcessStartInfo
            {
                FileName = python,
                Arguments = "-E -m desktop",
                WorkingDirectory = project,
                UseShellExecute = false,
                CreateNoWindow = true,
            };

            using (var process = Process.Start(startInfo))
            {
                process.WaitForExit();
                if (process.ExitCode == 0)
                {
                    return 0;
                }
            }

            return ShowError(
                "O Ayan Desktop não conseguiu iniciar. Verifique se a instalação desktop e o " +
                "Microsoft Edge WebView2 estão disponíveis. Para ver o erro no PowerShell, execute " +
                @".\.venv\Scripts\python.exe -m desktop na pasta do projeto.");
        }
        catch (Win32Exception)
        {
            return ShowError("Não foi possível abrir o ambiente Python do Ayan. Execute install.ps1 -Desktop.");
        }
    }

    private static int ShowError(string message)
    {
        MessageBox.Show(message, "Ayan Desktop", MessageBoxButtons.OK, MessageBoxIcon.Error);
        return 1;
    }
}
