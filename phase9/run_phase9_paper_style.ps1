param(
    [string]$Seeds = "1,2",
    [int]$TrainSteps = 25000,
    [int]$EvalEpisodes = 20
)

$python = "C:\Users\navid\AppData\Local\Programs\Python\Python310\python.exe"

& $python ".\phase9\paper_style_selfcomp_benchmark.py" `
    --seeds $Seeds `
    --train-steps $TrainSteps `
    --eval-episodes $EvalEpisodes
