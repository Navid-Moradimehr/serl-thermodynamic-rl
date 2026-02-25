param(
    [string]$EnvId = "CartPole-v1",
    [string]$Seeds = "1,2,3",
    [int]$TrainSteps = 25000,
    [int]$EvalEpisodes = 20
)

$python = "C:\Users\navid\AppData\Local\Programs\Python\Python310\python.exe"

& $python ".\phase9\self_competition_mountaincar.py" `
    --env-id $EnvId `
    --seeds $Seeds `
    --train-steps $TrainSteps `
    --eval-episodes $EvalEpisodes
