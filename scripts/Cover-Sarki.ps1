param(
    [Parameter(Mandatory)][string]$InputPath,
    [ValidateSet('rock', 'metal')][string]$Style = 'metal',
    [string]$Out,
    [int]$Bars = 0,
    [double]$Bpm = 0,
    [double]$Downbeat = -1,
    [string]$LeadStem,
    [string]$BeatGuide,
    [switch]$SynthLead,
    [switch]$SkipSeparation,
    [switch]$SkipLearnedRiff,
    [switch]$SkipTabSequence,
    [switch]$SkipPhraseGuitar,
    [switch]$TryMotifContinuation,
    [switch]$TryHarmonicMotif,
    [switch]$TryJointMotif,
    [switch]$GeneralMidi,
    [switch]$CleanD,
    [ValidateSet('D', 'E', 'E2')][string]$ArrangementMode = 'D',
    [ValidateSet('legacy', 'phrased', 'melodic_v2')][string]$SoloMode = 'legacy',
    [ValidateSet('legacy', 'bass_only', 'bass_aware')][string]$ChordMode = 'legacy',
    [string]$RiffSelectorCheckpoint,
    [string]$PlannerCheckpoint,
    [string]$CacheDir,
    [switch]$AddSolo,
    [switch]$MidiOnly,
    [int]$LeadTrack = -1
)

$ErrorActionPreference = 'Stop'
$project = Split-Path -Parent $PSScriptRoot
$projectRoot = Split-Path -Parent $project
$workspace = (Resolve-Path (Join-Path $project '..\..')).Path
$python = Join-Path $workspace 'Labs\MIT_Lab3\.venv\Scripts\python.exe'
$auditDeps = Join-Path $projectRoot 'DL-project-upstream\outputs\audit_deps'
$outputs = Join-Path $project 'outputs'
$mainOutputs = Join-Path $projectRoot 'DL-project-main\DL-project-main\outputs'
$assetOutputs = if (Test-Path (Join-Path $outputs 'audio_models')) { $outputs } else { $mainOutputs }
$models = Join-Path $assetOutputs 'audio_models'
$band = Join-Path $assetOutputs 'gigamidi_band'
if (-not (Test-Path -LiteralPath $python)) { throw "Python environment not found: $python" }
if (-not (Test-Path -LiteralPath $InputPath)) { throw "Input file not found: $InputPath" }
$inputFile = (Resolve-Path -LiteralPath $InputPath).Path
if (-not $Out) {
    $stem = [IO.Path]::GetFileNameWithoutExtension($inputFile)
    $tag = if ($CleanD) { "cleanD_$Style" } else { $Style }
    $Out = Join-Path (Join-Path $outputs 'covers') ("{0}_{1}_{2}" -f $stem, $tag, (Get-Date -Format 'yyyyMMdd-HHmmss'))
}
$synth = Get-ChildItem (Join-Path $assetOutputs 'listening_tools') -Recurse -File -Filter 'fluidsynth.exe' |
    Select-Object -First 1 -ExpandProperty FullName
if (-not $MidiOnly -and -not $synth) { throw "FluidSynth executable not found under $(Join-Path $assetOutputs 'listening_tools')." }
$generalFont = Join-Path $auditDeps 'pretty_midi\TimGM6mb.sf2'
if (-not $MidiOnly -and -not (Test-Path -LiteralPath $generalFont)) { throw "General MIDI SoundFont not found: $generalFont" }

if ($CleanD) {
    if ($PlannerCheckpoint -and -not (Test-Path -LiteralPath $PlannerCheckpoint)) {
        throw "Planner checkpoint not found: $PlannerCheckpoint"
    }
    $planner = if ($PlannerCheckpoint) { (Resolve-Path -LiteralPath $PlannerCheckpoint).Path } else {
        Join-Path $outputs 'clean_band_v2\run_clean_v2\band_planner_clean_v2.pt'
    }
    if (-not (Test-Path -LiteralPath $planner)) { throw "Clean planner checkpoint not found: $planner" }
    $command = @(
        '-m', 'songgen.cover.cover_song', $inputFile,
        $planner, '-', $Out,
        '--style', $Style, '--arrangement-mode', $ArrangementMode, '--chord-mode', $ChordMode, '--solo-mode', $SoloMode, '--full-song', '--mp3'
    )
    if ($AddSolo) { $command += @('--add-solo') }
    if ($RiffSelectorCheckpoint) {
        if (-not (Test-Path -LiteralPath $RiffSelectorCheckpoint)) { throw "Riff selector checkpoint not found: $RiffSelectorCheckpoint" }
        $command += @('--riff-selector-checkpoint', (Resolve-Path -LiteralPath $RiffSelectorCheckpoint).Path)
    }
    if ($CacheDir) { $command += @('--cache-dir', $CacheDir) }
    if ($LeadTrack -ge 0) { $command += @('--lead-track', $LeadTrack) }
    if ($MidiOnly) {
        $command += @('--midi-only')
    } else {
        $command += @('--synth', $synth, '--soundfont', $generalFont)
    }
} else {
    $command = @(
        '-m', 'songgen.cover.cover_song', $inputFile,
        (Join-Path $band 'run_v4_harmony\band_planner.pt'),
        (Join-Path $band $(if ($Style -eq 'metal') { 'run_v8_joint\character_groove.pt' } else { 'run_v6_character\character_groove.pt' })),
        $Out, '--style', $Style, '--synth', $synth,
        '--soundfont', (Join-Path $auditDeps 'pretty_midi\TimGM6mb.sf2')
    )
    $riff = Join-Path $band 'run_riff\riff_continuation.pt'
    if (-not $SkipLearnedRiff -and (Test-Path $riff)) { $command += @('--riff-model', $riff) }
    $bassTab = Join-Path $assetOutputs 'guitar_techs\paired_tabs_audit.json'
    if (-not $SkipLearnedRiff -and (Test-Path $bassTab)) { $command += @('--bass-tab-profile', $bassTab) }
    $tabSequence = Join-Path $assetOutputs 'guitar_techs\tab_sequence\tab_sequence.pt'
    if (-not $SkipTabSequence -and (Test-Path $tabSequence)) { $command += @('--tab-sequence-model', $tabSequence) }
    $phraseGuitar = Join-Path $assetOutputs 'guitar_techs\phrase_guitar\phrase_guitar.pt'
    if (-not $SkipPhraseGuitar -and (Test-Path $phraseGuitar)) { $command += @('--phrase-guitar-model', $phraseGuitar) }
    $motif = Join-Path $assetOutputs 'guitar_techs\motif_continuation\motif_continuation.pt'
    if (@($TryMotifContinuation,$TryHarmonicMotif,$TryJointMotif).Where({ $_ }).Count -gt 1) {
        throw 'Choose one experimental motif model.'
    }
    if ($TryMotifContinuation) {
        if (-not (Test-Path $motif)) { throw 'The experimental motif checkpoint was not found.' }
        $command += @('--motif-continuation-model', $motif)
    }
    if ($TryHarmonicMotif) {
        $harmonicMotif = Join-Path $assetOutputs 'guitar_techs\harmonic_motif\harmonic_motif.pt'
        if (-not (Test-Path $harmonicMotif)) { throw 'The harmonic motif checkpoint was not found.' }
        $command += @('--motif-continuation-model', $harmonicMotif)
    }
    if ($TryJointMotif) {
        $jointMotif = Join-Path $assetOutputs 'guitar_techs\joint_motif\joint_motif.pt'
        if (-not (Test-Path $jointMotif)) { throw 'The joint motif checkpoint was not found.' }
        $command += @('--motif-continuation-model', $jointMotif)
    }
}
if ([IO.Path]::GetExtension($inputFile) -notin @('.mid', '.midi')) {
    $pitchModel = Join-Path $models 'basic_pitch.onnx'
    if (-not (Test-Path -LiteralPath $pitchModel)) { throw "Pitch transcription model not found: $pitchModel" }
    $command += @('--pitch-model', $pitchModel)
    if (-not $SkipSeparation) {
        $sepModel = Join-Path $models '955717e8-8726e21a.th'
        if (-not (Test-Path -LiteralPath $sepModel)) { throw "Stem separator model not found: $sepModel" }
        $command += @('--separator-model', $sepModel)
    }
    if (Test-Path (Join-Path $models 'small0.ckpt')) {
        $command += @('--beat-model', (Join-Path $models 'small0.ckpt'))
    }
}
if (-not $GeneralMidi -and -not $MidiOnly) {
    $dist = Join-Path $models 'EGuitarFSBS-dist2 SF2-20220911\EGuitarFSBS-dist2 bridge 20220911.sf2'
    $clean = Join-Path $models 'EGuitarFSBS-clean bridge small SF2-20260807\EGuitarFSBS-clean bridge small 20260807.sf2'
    $drums = Join-Path $models 'MuldjordKit-SF2-20201018\MuldjordKit 20201018.sf2'
    if (Test-Path $clean) { $command += @('--clean-bank', $clean) }
    if ($Style -eq 'metal' -and (Test-Path $dist)) { $command += @('--guitar-bank', $dist) }
    if ($Style -eq 'rock' -and (Test-Path $clean)) { $command += @('--guitar-bank', $clean) }
    if (Test-Path $drums) { $command += @('--drum-bank', $drums) }
    if (-not $CleanD) {
        $guitarData = Join-Path $assetOutputs 'guitar_techs'
        $mutes = Join-Path $guitarData 'palm_mutes.npz'
        $expression = Join-Path $guitarData 'expression.json'
        $vibrato = Join-Path $guitarData 'vibrato_profile.json'
        if ($Style -eq 'metal' -and (Test-Path $mutes)) { $command += @('--mute-bank', $mutes) }
        if (Test-Path $expression) { $command += @('--guitar-expression', $expression) }
        if (Test-Path $vibrato) { $command += @('--vibrato-profile', $vibrato) }
    }
}
if ($Bars -gt 0) { $command += @('--bars', $Bars) }
if ($Bpm -gt 0) { $command += @('--bpm', $Bpm.ToString([Globalization.CultureInfo]::InvariantCulture)) }
if ($Downbeat -ge 0) { $command += @('--downbeat', $Downbeat.ToString([Globalization.CultureInfo]::InvariantCulture)) }
if ($LeadStem) { $command += @('--lead-stem', (Resolve-Path -LiteralPath $LeadStem).Path) }
if ($BeatGuide) { $command += @('--beat-guide', (Resolve-Path -LiteralPath $BeatGuide).Path) }
if ($SynthLead) { $command += @('--synth-lead') }

$prior = $env:PYTHONPATH
try {
    $env:PYTHONPATH = @((Join-Path $project 'src'), (Join-Path $assetOutputs 'audio_deps'),
                       (Join-Path $assetOutputs 'audio_model_deps'), $auditDeps, $prior) -join [IO.Path]::PathSeparator
    & $python @command
    if ($LASTEXITCODE -ne 0) { throw "Cover generation exited with code $LASTEXITCODE." }
    if ($CleanD) {
        if (-not $MidiOnly) { Write-Output (Join-Path $Out 'cover.mp3') }
    } elseif ($Style -eq 'metal') {
        $arrangement = Join-Path $Out 'arrangement'
        $plan = Join-Path $arrangement 'plan.json'
        $density = Join-Path $band 'run_arrangement_density\arrangement_density.pt'
        $boundaries = Join-Path $band 'run_recurrence_boundaries\recurrence_boundaries.pt'
        $solo = Join-Path $outputs 'guitar_techs\joint_motif\joint_motif.pt'
        $planArgs = @((Join-Path $PSScriptRoot 'plan_automatic_arrangement.py'), $Out, $density, $plan,
                      '--boundary-model', $boundaries)
        if ([IO.Path]::GetExtension($inputFile) -in @('.mid', '.midi')) {
            $planArgs += @('--midi-source', $inputFile)
        }
        & $python @planArgs
        if ($LASTEXITCODE -ne 0) { throw "Metal arrangement planning exited with code $LASTEXITCODE." }
        $renderBanks = foreach ($bankPath in @($dist, $clean, $drums, $mutes)) {
            if ($bankPath -and (Test-Path -LiteralPath $bankPath)) { $bankPath } else { '-' }
        }
        $font = Join-Path $auditDeps 'pretty_midi\TimGM6mb.sf2'
        $renderArgs = @((Join-Path $PSScriptRoot 'render_section_arrangement.py'), $Out, $plan,
                        $arrangement, $synth, $font) + @($renderBanks) + @('--solo-model', $solo)
        if ($vibrato -and (Test-Path -LiteralPath $vibrato)) { $renderArgs += @('--solo-vibrato', $vibrato) }
        $leadBank = Join-Path $outputs 'guitar_techs\lead_vibrato_di.npz'
        if (-not $GeneralMidi -and (Test-Path -LiteralPath $leadBank)) {
            $renderArgs += @('--lead-bank', $leadBank)
        }
        $leadRhythm = Join-Path $outputs 'guitar_techs\lead_rhythm\lead_rhythm.pt'
        if (Test-Path -LiteralPath $leadRhythm) { $renderArgs += @('--lead-rhythm', $leadRhythm) }
        & $python @renderArgs
        if ($LASTEXITCODE -ne 0) { throw "Metal solo rendering exited with code $LASTEXITCODE." }
        Write-Output (Join-Path $arrangement 'cover.wav')
    }
} finally {
    $env:PYTHONPATH = $prior
}
