#define Product "计算光刻工具"
#define Version "1.81"
#define ExeName Product + ".exe"

[Setup]
AppId={{E76CD154-BC19-4B70-A60B-BB35C13748BB}
AppName={#Product}
AppVersion={#Version}
AppVerName={#Product} V{#Version}
VersionInfoVersion={#Version}.0.0
VersionInfoProductName={#Product}
PrivilegesRequired=lowest
DefaultDirName={localappdata}\Programs\LithoDesktop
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
Source: "dist-v181\{#Product}\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{userprograms}\{#Product}"; Filename: "{app}\{#ExeName}"; WorkingDir: "{app}"
Name: "{userdesktop}\{#Product}"; Filename: "{app}\{#ExeName}"; WorkingDir: "{app}"; Tasks: desktopicon
