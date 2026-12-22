from setuptools import setup

PACKAGE = 'regain_sim'

setup(
    name=PACKAGE,
    version='1.0.0',
    packages=[PACKAGE],
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + PACKAGE]),
        ('share/' + PACKAGE, ['package.xml']),
        ('share/' + PACKAGE + '/config', ['config/bridge_base.yaml']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    description='Shared simulation library for REGAIN SITL flights.',
    license='Proprietary',
)
