"""
Prueba una red neuronal como IGM del KR16 en la simulación del lab.

  1. DGM:         q -> pose   (tabla MDH)
  2. Red:         pose -> q   (entrenada con MSE)
  3. Simulación:  le manda al robot la q que predice la red

Cómo correrlo en la VM (una terminal para cada comando):
  ros2 launch ecn_manip simulation_launch.py robot:=kr16
  cd ~/red_kr16 && venv/bin/python probar_red.py

En RViz: "target" es la pose que le pedimos a la red y "tool0" es a donde llegó
el robot. Si la red acierta, los dos quedan encimados.

Con Enter se pausa el robot, y con Enter otra vez sigue. Con Ctrl+C se sale.
"""
import os
import sys
from math import cos, pi, sin
from select import select

import torch
from torch import nn

# True:  entrena con una sola rama del IGM (la red aprende bien)
# False: entrena con todas las ramas       (la red las promedia y falla)
UNA_RAMA = True

# Rangos de las articulaciones en radianes: [q1, q2, q3, q4, q5, q6]
LIMITES = ([-3.2289, -2.7053, -2.2689, -6.1087, -2.2689, -6.1087],   # todo el robot
           [ 3.2289,  0.6109,  2.6878,  6.1087,  2.2689,  6.1087])
RAMA    = ([-pi, -pi / 2, 0.0,    -pi, 0.2, -pi],                    # una sola rama
           [ pi,  0.0,    pi / 2,  pi, 2.2,  pi])


# ------------------------------------------------------------------ 1. DGM
def dgm(q):
    """q (N x 6)  ->  pose del efector (N x 4 x 4)"""
    tabla_mdh = [
        # alpha     a       theta            r
        (pi,       0.0,    q[:, 0],         -0.675),
        (pi / 2,   0.26,   q[:, 1],          0.0),
        (0.0,      0.68,   q[:, 2] - pi / 2, 0.0),
        (pi / 2,  -0.035,  q[:, 3],         -0.67),
        (-pi / 2,  0.0,    q[:, 4],          0.0),
        (pi / 2,   0.0,    q[:, 5],          0.0),
        (pi,       0.0,    0 * q[:, 0] + pi, 0.158),   # muñeca -> efector
    ]
    M = torch.eye(4).repeat(len(q), 1, 1)
    for alpha, a, theta, r in tabla_mdh:
        ca, sa, ct, st = cos(alpha), sin(alpha), torch.cos(theta), torch.sin(theta)
        T = torch.zeros(len(q), 4, 4)
        T[:, 0, 0] = ct;      T[:, 0, 1] = -st;                           T[:, 0, 3] = a
        T[:, 1, 0] = ca * st; T[:, 1, 1] = ca * ct; T[:, 1, 2] = -sa;     T[:, 1, 3] = -sa * r
        T[:, 2, 0] = sa * st; T[:, 2, 1] = sa * ct; T[:, 2, 2] = ca;      T[:, 2, 3] = ca * r
        T[:, 3, 3] = 1
        M = M @ T
    return M


def q_al_azar(n, rango):
    minimo, maximo = torch.tensor(rango[0]), torch.tensor(rango[1])
    return minimo + (maximo - minimo) * torch.rand(n, 6)


# ------------------------------------------------------------------ 2. Red
def crear_red():
    return nn.Sequential(
        nn.Linear(9, 256), nn.SiLU(),
        nn.Linear(256, 256), nn.SiLU(),
        nn.Linear(256, 256), nn.SiLU(),
        nn.Linear(256, 256), nn.SiLU(),
        nn.Linear(256, 12),
    )


def entrada(M):
    """Pose -> 9 números: la posición y dos columnas de la rotación."""
    return torch.cat([M[:, :3, 3], M[:, :3, 0], M[:, :3, 1]], dim=1)


def entrenar(red, pasos=20000):
    optimizador = torch.optim.Adam(red.parameters(), lr=1e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizador, pasos)

    for paso in range(pasos):
        q = q_al_azar(1024, RAMA if UNA_RAMA else LIMITES)      # q al azar...
        x = entrada(dgm(q))                                     # ...y su pose
        y = torch.cat([torch.sin(q), torch.cos(q)], dim=1)      # seno y coseno: sin saltos en ±180°

        loss = nn.functional.mse_loss(red(x), y)
        optimizador.zero_grad()
        loss.backward()
        optimizador.step()
        scheduler.step()

        if paso % 2000 == 0:
            print(f"paso {paso:5d}   MSE {loss.item():.5f}")


def predecir_q(red, M):
    """Pose -> q, dentro de los límites del robot."""
    with torch.no_grad():
        y = red(entrada(M))
    q = torch.atan2(y[:, :6], y[:, 6:])                         # de seno y coseno a ángulo
    return q.clamp(torch.tensor(LIMITES[0]), torch.tensor(LIMITES[1]))


def error(M, M_objetivo):
    """Distancia (mm) y ángulo (grados) entre dos poses."""
    distancia = 1000 * (M[:, :3, 3] - M_objetivo[:, :3, 3]).norm(dim=1)
    R = M[:, :3, :3].transpose(1, 2) @ M_objetivo[:, :3, :3]
    coseno = (R[:, 0, 0] + R[:, 1, 1] + R[:, 2, 2] - 1) / 2
    return distancia, torch.rad2deg(torch.acos(coseno.clamp(-1, 1)))


# ----------------------------------------------------------- 3. Simulación
def simular(red):
    import rclpy
    from geometry_msgs.msg import TransformStamped
    from scipy.spatial.transform import Rotation
    from sensor_msgs.msg import JointState
    from tf2_ros import TransformBroadcaster

    rclpy.init()
    nodo = rclpy.create_node("red_neuronal")
    robot = nodo.create_publisher(JointState, "/main_control/command", 10)
    rviz = TransformBroadcaster(nodo)

    # En pausa mandamos velocidad cero, para que el robot se quede donde está
    quieto = JointState()
    quieto.velocity = [0.0] * 6
    pausado = False
    print("Enter: pausar / seguir     Ctrl+C: salir")

    while rclpy.ok():
        # Una pose objetivo que sabemos que el robot puede alcanzar
        M_objetivo = dgm(q_al_azar(1, RAMA))
        q = predecir_q(red, M_objetivo)

        mm, grados = error(dgm(q), M_objetivo)
        print(f"q = {[round(v, 2) for v in q[0].tolist()]}   "
              f"error: {mm.item():.0f} mm, {grados.item():.1f} grados")

        # La q que va al robot
        comando = JointState()
        comando.position = q[0].tolist()

        # La pose objetivo que se dibuja en RViz
        objetivo = TransformStamped()
        objetivo.header.frame_id = "base_link"
        objetivo.child_frame_id = "target"
        t = objetivo.transform.translation
        t.x, t.y, t.z = M_objetivo[0, :3, 3].tolist()
        r = objetivo.transform.rotation
        r.x, r.y, r.z, r.w = Rotation.from_matrix(M_objetivo[0, :3, :3].tolist()).as_quat().tolist()

        # Se manda 10 veces por segundo durante 5 s: si dejamos de mandar,
        # los sliders de la ventana del lab retoman el control del robot.
        envios = 0
        while rclpy.ok() and envios < 50:
            robot.publish(quieto if pausado else comando)
            objetivo.header.stamp = nodo.get_clock().now().to_msg()
            rviz.sendTransform(objetivo)

            # Espera 0.1 s; si en ese rato presionas Enter, pausa o sigue
            if select([sys.stdin], [], [], 0.1)[0]:
                sys.stdin.readline()
                pausado = not pausado
                print("-- PAUSA (Enter para seguir)" if pausado else "-- Sigue")
            if not pausado:
                envios += 1


# ------------------------------------------------------------------- main
if __name__ == "__main__":
    archivo = "red_una_rama.pt" if UNA_RAMA else "red_todas_las_ramas.pt"
    red = crear_red()

    if os.path.exists(archivo):             # ya la entrenamos antes
        red.load_state_dict(torch.load(archivo))
    else:                                   # primera vez
        entrenar(red)
        torch.save(red.state_dict(), archivo)

    M = dgm(q_al_azar(10000, RAMA))
    mm, grados = error(dgm(predecir_q(red, M)), M)
    print(f"Error mediano en 10000 poses: {mm.median().item():.0f} mm, {grados.median().item():.1f} grados")

    try:
        simular(red)
    except KeyboardInterrupt:               # Ctrl+C para salir
        pass
