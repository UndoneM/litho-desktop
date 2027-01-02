#define Product "计算光刻研究工具"
#define Version "2.25"
#define ExeName Product + ".exe"

[Setup]
AppId={{1EED47D0-101A-4B9E-8AE4-460EE471C321}
AppName={#Product}
AppVersion={#Version}
AppVerName={#Product} V{#Version}
VersionInfoVersion={#Version}.0.0
VersionInfoProductName={#Product}
PrivilegesRequired=lowest
DefaultDirName={localappdata}\Programs\LithoDesktop-v225
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
SetupArchitecture=x64
DisableProgramGroupPage=yes
Uninstallable=yes
UninstallDisplayIcon={app}\{#ExeName}
SetupIconFile=app.ico
OutputDir=..\{#Product}-{#Version}
OutputBaseFilename=LithoDesktop-Setup-x64
Compression=lzma2/fast
SolidCompression=yes
WizardStyle=modern

[Languages]
Name: "zhcn"; MessagesFile: "compiler:Languages\ChineseSimplified.isl"

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; Flags: unchecked

[Files]
Source: "dist-v225\{#Product}\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{userprograms}\{#Product} V{#Version}"; Filename: "{app}\{#ExeName}"; WorkingDir: "{app}"
Name: "{userdesktop}\{#Product} V{#Version}"; Filename: "{app}\{#ExeName}"; WorkingDir: "{app}"; Tasks: desktopicon
