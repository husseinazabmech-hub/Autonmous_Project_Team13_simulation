from setuptools import setup

package_name = 'ugv_perception'

setup(
    name=package_name,
    version='0.1.0',
    packages=[package_name],
    data_files=[
        ('share/ament_index/resource_index/packages',
         ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='UGV Team',
    maintainer_email='user@example.com',
    description='UGV perception subsystem',
    license='MIT',
    entry_points={
        'console_scripts': [
            'lane_detector_v2 = ugv_perception.lane_detector_v2:main',
            'obstacle_detector = ugv_perception.obstacle_detector:main',
            'lane_detector = ugv_perception.lane_detector:main',
            'obstacle_detector_v2 = ugv_perception.obstacle_detector_v2:main',
        ],
    },
)
