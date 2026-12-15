// Windows x64 portable launcher: keep one verified copy per release.
using System;
using System.Diagnostics;
using System.IO;
using System.IO.Compression;
using System.Reflection;
using System.Security.Cryptography;
using System.Windows.Forms;

[assembly: AssemblyTitle("Vazhe")]
[assembly: AssemblyProduct("Vazhe")]

static class Standalone
{
    static Stream Resource(string name)
    {
        return Assembly.GetExecutingAssembly().GetManifestResourceStream(name);
    }

    static string Digest(Stream stream)
    {
        using (var sha = new SHA256CryptoServiceProvider())
            return BitConverter.ToString(sha.ComputeHash(stream)).Replace("-", "");
    }

    static bool Verified(string folder)
    {
        if (!Directory.Exists(folder)) return false;
        using (var manifest = new StreamReader(Resource("manifest")))
        {
            string row;
            while ((row = manifest.ReadLine()) != null)
            {
                string path = Path.Combine(folder, row.Substring(65));
                if (!File.Exists(path)) return false;
                using (var stream = File.OpenRead(path))
                    if (Digest(stream) != row.Substring(0, 64)) return false;
            }
        }
        return true;
    }

    static void Install(string folder)
    {
        string staging = folder + "-" + Guid.NewGuid().ToString("N");
        Directory.CreateDirectory(staging);
        try
        {
            using (var archive = new ZipArchive(Resource("files"), ZipArchiveMode.Read))
                archive.ExtractToDirectory(staging);
            if (!Verified(staging)) throw new InvalidDataException("Vazhe files failed verification.");
            // Another first launch can complete while we're unpacking.
            if (Directory.Exists(folder))
            {
                if (Verified(folder)) return;
                Directory.Move(folder, staging + "-damaged");
            }
            try { Directory.Move(staging, folder); }
            catch (IOException) { if (!Verified(folder)) throw; }
        }
        finally
        {
            if (Directory.Exists(staging)) Directory.Delete(staging, true);
        }
    }

    [STAThread]
    static int Main(string[] args)
    {
        bool check = args.Length == 1 && args[0] == "--self-test";
        try
        {
            string version;
            using (var manifest = Resource("manifest")) version = Digest(manifest).Substring(0, 20);
            string local = Environment.GetEnvironmentVariable("LOCALAPPDATA") ??
                Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData);
            string folder = Path.Combine(local, "Vazhe", "runtime", version);
            if (!Verified(folder)) Install(folder);
            using (var app = Process.Start(new ProcessStartInfo(Path.Combine(folder, "Vazhe.exe")) {
                UseShellExecute = false, WorkingDirectory = folder, Arguments = check ? "--self-test" : ""
            }))
            {
                if (check) { app.WaitForExit(); return app.ExitCode; }
            }
            return 0;
        }
        catch (Exception ex)
        {
            if (check) { Console.Error.WriteLine(ex); return 1; }
            MessageBox.Show("Could not open Vazhe.\n\n" + ex.Message, "Vazhe",
                            MessageBoxButtons.OK, MessageBoxIcon.Error);
            return 1;
        }
    }
}
