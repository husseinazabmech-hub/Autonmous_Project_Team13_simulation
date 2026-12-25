from setuptools import find_packages, setup

package_name = 'ugv_localization'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='hussein_azab',
    maintainer_email='hussein_azab@todo.todo',
    description='TODO: Package description',
    license='TODO: License declaration',
    extras_require={
        'test': [
            'pytest',
        ],
    },
    entry_points={
        'console_scripts': [
            'noise_node = ugv_localization.noise_node:main',
            'motion_noise_node = ugv_localization.motion_noise_node:main',
            'ekf_node = ugv_localization.ekf_node:main',
        ],
    },
)
